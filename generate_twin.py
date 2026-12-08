import os
import cv2
import numpy as np
import pydicom
from pydicom.dataset import FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from scipy.io import savemat
from scipy.ndimage import gaussian_filter, binary_fill_holes

# ==========================================
# 1. Load & Clean Panel A
# ==========================================
img_bgr = cv2.imread("image.png")
if img_bgr is None:
    raise FileNotFoundError("Could not find 'image.png'.")

H_full, W_full, _ = img_bgr.shape
panel_a = img_bgr[int(H_full * 0.03):int(H_full * 0.97), int(W_full * 0.012):int(W_full * 0.285)]

NX, NY, NZ = 128, 128, 256
panel_a_resized = cv2.resize(panel_a, (NX, NZ), interpolation=cv2.INTER_CUBIC)
panel_a_resized = cv2.flip(panel_a_resized, 0)

gray = cv2.cvtColor(panel_a_resized, cv2.COLOR_BGR2GRAY)
hsv  = cv2.cvtColor(panel_a_resized, cv2.COLOR_BGR2HSV)

# Erase text
gray[222:, :] = 0
hsv[222:, :, :] = 0

# Mirror skull
cx = 61.0
for z in range(185, 222):
    for x in range(0, 46):
        mirror_x = min(int(2 * cx - x), NX - 1)
        gray[z, x] = gray[z, mirror_x]
        hsv[z, x]  = hsv[z, mirror_x]

# ==========================================
# 2. Segment Tumors Flawlessly
# ==========================================
H_chan, S_chan, V_chan = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
mask_cool = (H_chan >= 95) & (S_chan >= 42) & (V_chan >= 65)
mask_warm = (H_chan <= 38) & (S_chan >= 55) & (V_chan >= 110)
mask_white_core = (V_chan >= 210) & (S_chan >= 15)
mask_white_core[170:, :] = False

tumor_mask_2d = mask_cool | mask_warm | mask_white_core
tumor_mask_2d[180:, :] = False
tumor_mask_2d[:12, :]  = False

kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
tumor_mask_2d = cv2.morphologyEx(tumor_mask_2d.astype(np.uint8), cv2.MORPH_CLOSE, kernel_close)
tumor_mask_2d = binary_fill_holes(tumor_mask_2d)

num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(tumor_mask_2d.astype(np.uint8))
clean_tumor_2d = np.zeros_like(tumor_mask_2d, dtype=bool)
for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] >= 5:
        clean_tumor_2d[labels == i] = True
tumor_mask_2d = clean_tumor_2d

# ==========================================
# 3. Build Organic 3D Anatomy
# ==========================================
Z_3d, Y_3d, X_3d = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing='ij')
y_center = NY // 2

body_mask_3d  = np.zeros((NZ, NY, NX), dtype=np.float32)
bone_mask_3d  = np.zeros((NZ, NY, NX), dtype=np.float32)
tumor_mask_3d = np.zeros((NZ, NY, NX), dtype=np.float32)
volume_hu     = np.full((NZ, NY, NX), -1000, dtype=np.int16)

# 3A. Extrude the Body Surface Smoothly
body_mask_2d = binary_fill_holes(gray > 18)
for z in range(NZ):
    x_body = np.where(body_mask_2d[z, :])[0]
    if len(x_body) < 4: continue
    x_min, x_max = x_body[0], x_body[-1]
    half_width = max((x_max - x_min) / 2.0, 1.0)
    ap_semi_axis = min(max(half_width * 0.68, 5.0), 38.0)
    for x in x_body:
        norm_x = (x - (x_min + x_max) / 2.0) / half_width
        local_thickness = ap_semi_axis * np.sqrt(max(1.0 - norm_x**2, 0.0))
        dist_y = np.abs(np.arange(NY) - y_center)
        body_mask_3d[z, dist_y <= local_thickness, x] = 1.0

# 3B. Smooth 3D Lungs (Ellipsoids instead of flat cuts)
lung_l = (((X_3d - 42) / 15.0)**2 + ((Y_3d - y_center - 1) / 19.0)**2 + ((Z_3d - 128) / 26.0)**2) <= 1.0
lung_r = (((X_3d - 80) / 15.0)**2 + ((Y_3d - y_center - 1) / 19.0)**2 + ((Z_3d - 128) / 26.0)**2) <= 1.0
lung_mask_3d = (lung_l | lung_r).astype(np.float32)

# 3C. Sculpt the Organic 3D Skeleton
# 1. Skull Dome
skull_outer = (((X_3d - cx) / 27.0)**2 + ((Y_3d - y_center) / 30.0)**2 + ((Z_3d - 202.0) / 23.0)**2) <= 1.0
skull_inner = (((X_3d - cx) / 22.5)**2 + ((Y_3d - y_center) / 25.5)**2 + ((Z_3d - 202.0) / 18.5)**2) < 1.0
jaw_base = (((X_3d - cx) / 14.0)**2 + ((Y_3d - y_center) / 14.0)**2 + ((Z_3d - 176.0) / 10.0)**2) <= 1.0
bone_mask_3d[skull_outer & (~skull_inner) & (Z_3d >= 176)] = 1.0
bone_mask_3d[jaw_base] = 1.0

# 2. Continuous Curved Spine
spine_y = y_center + 6.0 * np.sin((Z_3d - 20) / 156.0 * np.pi)
spine = ((X_3d - cx)**2 / 6.5**2 + (Y_3d - spine_y)**2 / 5.5**2) <= 1.0
spine_gaps = np.sin(Z_3d * 0.9) > -0.5 # Adds natural vertebral ridges without breaking connection
bone_mask_3d[spine & spine_gaps & (Z_3d >= 22) & (Z_3d <= 178)] = 1.0

# 3. Organic Ribcage (3D Cosine Wave sloping downward from spine)
rib_hull_outer = ((X_3d - cx)**2 / 32.0**2 + (Y_3d - y_center - 2.0)**2 / 28.0**2) <= 1.0
rib_hull_inner = ((X_3d - cx)**2 / 26.0**2 + (Y_3d - y_center - 2.0)**2 / 23.0**2) <= 1.0
rib_zone = rib_hull_outer & (~rib_hull_inner) & (Z_3d > 95) & (Z_3d < 160)
rib_wave = np.cos((Z_3d * 0.40) + (np.abs(X_3d - cx) * 0.30)) # Mathematical downward slope
bone_mask_3d[rib_zone & (rib_wave > 0.3)] = 1.0
bone_mask_3d[rib_zone & (np.abs(X_3d - cx) < 6)] = 1.0 # Sternum & spine connections

# 4. Shoulders & Pelvic Bowls
pelvis_l = (((X_3d - 40) / 12.0)**2 + ((Y_3d - y_center) / 14.0)**2 + ((Z_3d - 30) / 18.0)**2) <= 1.0
pelvis_r = (((X_3d - 82) / 12.0)**2 + ((Y_3d - y_center) / 14.0)**2 + ((Z_3d - 30) / 18.0)**2) <= 1.0
bone_mask_3d[pelvis_l | pelvis_r] = 1.0

clav_l = (((X_3d - 38) / 18.0)**2 + ((Y_3d - y_center + 4) / 4.0)**2 + ((Z_3d - 156) / 4.0)**2) <= 1.0
clav_r = (((X_3d - 84) / 18.0)**2 + ((Y_3d - y_center + 4) / 4.0)**2 + ((Z_3d - 156) / 4.0)**2) <= 1.0
bone_mask_3d[clav_l | clav_r] = 1.0

# Melt the skeleton together into a smooth, organic structure (No blockiness)
bone_mask_3d = gaussian_filter(bone_mask_3d, sigma=1.2)
bone_mask_3d[lung_mask_3d > 0] = 0.0 # Clean lungs

# ==========================================
# 4. Extrude Organic 3D Tumors
# ==========================================
dist_map = cv2.distanceTransform(tumor_mask_2d.astype(np.uint8), cv2.DIST_L2, 5)
num_t, t_labels, _, _ = cv2.connectedComponentsWithStats(tumor_mask_2d.astype(np.uint8))

for i in range(1, num_t):
    comp_mask = (t_labels == i)
    max_r = np.max(dist_map[comp_mask])
    tz_list, tx_list = np.where(comp_mask)
    for tz, tx in zip(tz_list, tx_list):
        local_r = dist_map[tz, tx]
        half_depth = max(np.sqrt(max(max_r**2 - (max_r - local_r)**2, 1.0)) * 1.35, 4.0)
        tumor_mask_3d[tz, np.abs(np.arange(NY) - y_center) <= half_depth, tx] = 1.0

tumor_mask_3d = gaussian_filter(tumor_mask_3d, sigma=0.8)

# ==========================================
# 5. Map to Realistic Hounsfield Units
# ==========================================
body_mask_3d = gaussian_filter(body_mask_3d, sigma=1.0)
volume_hu[body_mask_3d > 0.3] = 45
volume_hu[lung_mask_3d > 0.5] = -720
volume_hu[bone_mask_3d > 0.35] = 650
volume_hu[tumor_mask_3d > 0.4] = 240

# ==========================================
# 6. Export Final DICOM & MATLAB Files
# ==========================================
output_dir = "Pediatric_Neuroblastoma_DICOM"
os.makedirs(output_dir, exist_ok=True)
study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
voxel_spacing = 2.5

for z in range(NZ):
    file_meta = pydicom.Dataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(f"{output_dir}/slice_{z:03d}.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientName = "DigitalTwin^Organic^PanelA"
    ds.PatientID = "AIMD-NB-002"
    ds.Modality = "CT"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
    ds.SOPClassUID, ds.SOPInstanceUID = file_meta.MediaStorageSOPClassUID, file_meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = NY, NX
    ds.PixelSpacing, ds.SliceThickness = [str(voxel_spacing), str(voxel_spacing)], str(voxel_spacing)
    ds.ImagePositionPatient = [0.0, 0.0, float(z * voxel_spacing)]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.InstanceNumber = z + 1
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
    ds.RescaleIntercept, ds.RescaleSlope = "0", "1"
    ds.WindowCenter, ds.WindowWidth = "50", "600"
    ds.PixelData = volume_hu[z, :, :].tobytes()
    ds.save_as(f"{output_dir}/slice_{z:03d}.dcm", write_like_original=False)

density_map     = np.ones_like(volume_hu, dtype=np.float32) * 1000.0
sound_speed_map = np.ones_like(volume_hu, dtype=np.float32) * 1540.0
density_map[lung_mask_3d > 0.5]     = 300.0
sound_speed_map[lung_mask_3d > 0.5] = 600.0
density_map[bone_mask_3d > 0.35]     = 1850.0
sound_speed_map[bone_mask_3d > 0.35] = 3100.0

savemat("kwave_digital_twin.mat", {
    "hu_volume": volume_hu,
    "body_mask": body_mask_3d > 0.3,
    "bone_mask": bone_mask_3d > 0.35,
    "lung_mask": lung_mask_3d > 0.5,
    "tumor_mask": tumor_mask_3d > 0.4,
    "density": density_map,
    "sound_speed": sound_speed_map,
    "dx_mm": voxel_spacing
})
print("Success! Hyper-realistic 3D Digital Twin generated.")