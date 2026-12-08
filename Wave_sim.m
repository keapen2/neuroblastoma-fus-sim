% =========================================================================
% 3D k-Wave Focused Ultrasound Targetability Simulation (Continuous Wave)
% =========================================================================
clearvars; close all; clc;
if exist('kwave_digital_twin_highres.mat', 'file')
    mat_file = 'kwave_digital_twin_highres.mat';
elseif exist('kwave_digital_twin.mat', 'file')
    mat_file = 'kwave_digital_twin.mat';
else
    error('Could not find kwave_digital_twin_highres.mat or kwave_digital_twin.mat.');
end
fprintf('Loading Organic Digital Twin from %s...\n', mat_file);
load(mat_file);

% 1. Permute Python arrays (Z, Y, X) to standard MATLAB coordinates (X, Y, Z)
c_full    = permute(double(sound_speed), [3, 2, 1]);
rho_full  = permute(double(density), [3, 2, 1]);
mask_full = permute(double(tumor_mask), [3, 2, 1]);

% 2. Dynamically Center a 64x64x64 Volume Around the Main Abdominal Tumor
Nx = 64; Ny = 64; Nz = 64;
[Nx_full, Ny_full, Nz_full] = size(mask_full);

% Initial search window covering the abdominal tumor region
x_init = min(60, Nx_full):min(123, Nx_full);
y_init = min(60, Ny_full):min(123, Ny_full);
z_init = min(100, Nz_full):min(163, Nz_full);
[tx0, ty0, tz0] = ind2sub([numel(x_init), numel(y_init), numel(z_init)], ...
    find(mask_full(x_init, y_init, z_init) > 0));

if isempty(tx0)
    x_range = x_init; y_range = y_init; z_range = z_init;
else
    cx_full = x_init(1) + round(mean(tx0)) - 1;
    cy_full = y_init(1) + round(mean(ty0)) - 1;
    cz_full = z_init(1) + round(mean(tz0)) - 1;

    % Center X and Z on the tumor; keep Y slightly posterior so anterior room remains for the transducer
    x_start = max(1, min(Nx_full - Nx + 1, cx_full - floor(Nx / 2)));
    y_start = max(1, min(Ny_full - Ny + 1, cy_full - round(Ny * 0.60)));
    z_start = max(1, min(Nz_full - Nz + 1, cz_full - floor(Nz / 2)));

    x_range = x_start:(x_start + Nx - 1);
    y_range = y_start:(y_start + Ny - 1);
    z_range = z_start:(z_start + Nz - 1);
end

% Calculate real-world spacing based on the Python export (dx_mm)
dx = dx_mm * 1e-3; dy = dx; dz = dx; 
kgrid = kWaveGrid(Nx, dx, Ny, dy, Nz, dz);
medium.sound_speed = c_full(x_range, y_range, z_range);
medium.density     = rho_full(x_range, y_range, z_range);
tumor_roi          = mask_full(x_range, y_range, z_range);
tumor_mask_roi     = tumor_roi > 0;
bone_roi           = double(medium.sound_speed > 2000);
bone_mask_roi      = bone_roi > 0;
lung_mask_roi      = medium.sound_speed < 1000;

if exist('body_mask', 'var')
    body_full = permute(double(body_mask), [3, 2, 1]);
    body_roi  = body_full(x_range, y_range, z_range) > 0;
elseif exist('hu_volume', 'var')
    hu_full   = permute(double(hu_volume), [3, 2, 1]);
    body_roi  = hu_full(x_range, y_range, z_range) > -500;
else
    body_roi  = true(Nx, Ny, Nz); % Fallback if no body/HU mask is present
end
soft_tissue_roi = body_roi & ~bone_mask_roi & ~lung_mask_roi & ~tumor_mask_roi;

% 2B. Realistic Heterogeneous Tissue Properties, Attenuation, & Nonlinearity
% Water coupling bath outside body (gives realistic skin acoustic impedance boundary)
medium.sound_speed(~body_roi) = 1482.0;
medium.density(~body_roi)     = 1000.0;

% Healthy soft tissue with subtle reproducible spatial heterogeneity (+/-1.5%)
rng(42);
tissue_var = smooth3(randn(Nx, Ny, Nz), 'gaussian', 5, 1.2);
tissue_var = tissue_var / max(std(tissue_var(:)), eps);
c_soft     = 1540.0 * (1 + 0.015 * tissue_var);
rho_soft   = 1040.0 * (1 + 0.015 * tissue_var);
medium.sound_speed(soft_tissue_roi) = max(1450.0, c_soft(soft_tissue_roi));
medium.density(soft_tissue_roi)     = max(950.0, rho_soft(soft_tissue_roi));

% Solid neuroblastoma tumor (slightly higher stiffness, density, & absorption)
medium.sound_speed(tumor_mask_roi) = 1575.0;
medium.density(tumor_mask_roi)     = 1065.0;

% Acoustic Attenuation (Power-Law: alpha = alpha_coeff * f^alpha_power)
% Units: alpha_coeff in dB/(MHz^y cm), where y = medium.alpha_power
alpha_water  = 0.002;  % Degassed coupling water [dB/(MHz^1.5 cm)]
alpha_tissue = 0.75;   % Healthy soft tissue [dB/(MHz^1.5 cm)]
alpha_tumor  = 1.05;   % Neuroblastoma tumor [dB/(MHz^1.5 cm)]
alpha_bone   = 10.0;   % Cortical bone / spine / ribs [dB/(MHz^1.5 cm)]
alpha_lung   = 40.0;   % Lung air-parenchyma barrier [dB/(MHz^1.5 cm)]

medium.alpha_power = 1.5;
medium.alpha_coeff = ones(Nx, Ny, Nz) * alpha_water;
medium.alpha_coeff(soft_tissue_roi) = alpha_tissue;
medium.alpha_coeff(tumor_mask_roi)  = alpha_tumor;
medium.alpha_coeff(bone_mask_roi)   = alpha_bone;
medium.alpha_coeff(lung_mask_roi)   = alpha_lung;

% Acoustic Nonlinearity Parameter (B/A) for finite-amplitude harmonic generation
medium.BonA = ones(Nx, Ny, Nz) * 5.0;
medium.BonA(soft_tissue_roi) = 6.5;
medium.BonA(tumor_mask_roi)  = 7.5;
medium.BonA(bone_mask_roi)   = 7.0;

% 3. Find the center of the tumor to set as the acoustic target
[tx, ty, tz] = ind2sub(size(tumor_roi), find(tumor_roi > 0));
if isempty(tx)
    focus_pos = [32, 32, 32];
else
    focus_pos = round([mean(tx), mean(ty), mean(tz)]);
end

% 4. Place a Focused Ultrasound (FUS) Transducer Outside the Body
transducer_pos = [focus_pos(1), 6, focus_pos(3)];
max_half_ap = min([focus_pos(1) - 2, Nx - focus_pos(1) - 1, focus_pos(3) - 2, Nz - focus_pos(3) - 1]);
diameter = min(41, 2 * floor(max_half_ap) - 1); % Wider aperture sharpens focus & reduces pre-focal shift
focal_offset_vox = round(18.0 / dx_mm);         % Compensate for 100 kHz diffraction + attenuation pre-focal shift
radius_of_curvature = max(round(norm(focus_pos - transducer_pos)) + focal_offset_vox, ceil(diameter / 2) + 1);
bowl_mask = makeBowl([Nx, Ny, Nz], transducer_pos, radius_of_curvature, diameter, focus_pos);

% 5. Configure the Continuous Ultrasound Beam (100 kHz)
freq = 100e3;         % 100 kHz (matches the 3 PPW grid resolution)
source_mag = 0.5e6;   % 0.5 MPa peak pressure
kgrid.makeTime(medium.sound_speed, 0.3, 1.2e-4); % 120 us wave travel time
source.p_mask = bowl_mask;
source.p = filterTimeSeries(kgrid, medium, source_mag * sin(2 * pi * freq * kgrid.t_array));

sensor.mask = ones(Nx, Ny, Nz);
sensor.record = {'p', 'p_max'};

% 6. Run the Acoustic Physics Simulation
disp('Running 3D k-Wave Continuous Wave Simulation...');
set(0, 'DefaultFigureWindowStyle', 'normal');

sensor_data = kspaceFirstOrder3D(kgrid, medium, source, sensor, ...
    'PMLInside', false, ...
    'PMLSize', 8, ...
    'PlotPML', false, ...
    'PlotLayout', false, ...
    'PlotSim', false, ...
    'DataCast', 'single');

p_max_3d = reshape(sensor_data.p_max, [Nx, Ny, Nz]);
Nt = size(sensor_data.p, 2);
p_4d = reshape(sensor_data.p, [Nx, Ny, Nz, Nt]);

% 6B. Coupled Pennes Bioheat Thermal Simulation (60 s Continuous Sonication)
disp('Running Coupled 3D Pennes Bioheat Thermal Simulation...');
T_points = round(3 * (1 / freq) / kgrid.dt);
if Nt >= T_points && T_points >= 4
    p_ss = reshape(extractAmpPhase(double(sensor_data.p(:, (Nt - T_points + 1):end)), ...
        1 / kgrid.dt, freq, 'Dim', 2), [Nx, Ny, Nz]);
else
    p_ss = double(p_max_3d);
end

alpha_np = db2neper(medium.alpha_coeff, medium.alpha_power) .* (2 * pi * freq) .^ medium.alpha_power;
Q_heat = alpha_np .* (p_ss .^ 2) ./ (medium.density .* medium.sound_speed);
Q_heat(~body_roi | logical(bowl_mask)) = 0.0; % Restrict heating to patient tissue

medium_th.density = medium.density;
medium_th.thermal_conductivity = ones(Nx, Ny, Nz) * 0.60; % Water [W/(m.K)]
medium_th.thermal_conductivity(soft_tissue_roi) = 0.50;
medium_th.thermal_conductivity(tumor_mask_roi)  = 0.55;
medium_th.thermal_conductivity(bone_mask_roi)   = 0.32;
medium_th.thermal_conductivity(lung_mask_roi)   = 0.28;

medium_th.specific_heat = ones(Nx, Ny, Nz) * 4184.0; % Water [J/(kg.K)]
medium_th.specific_heat(soft_tissue_roi) = 3600.0;
medium_th.specific_heat(tumor_mask_roi)  = 3700.0;
medium_th.specific_heat(bone_mask_roi)   = 1300.0;
medium_th.specific_heat(lung_mask_roi)   = 3886.0;

medium_th.blood_density             = 1060.0; % [kg/m^3]
medium_th.blood_specific_heat       = 3617.0; % [J/(kg.K)]
medium_th.blood_ambient_temperature = 37.0;   % [degC]
medium_th.blood_perfusion_rate      = zeros(Nx, Ny, Nz); % [1/s]
medium_th.blood_perfusion_rate(soft_tissue_roi) = 0.005;
medium_th.blood_perfusion_rate(tumor_mask_roi)  = 0.008;
medium_th.blood_perfusion_rate(lung_mask_roi)   = 0.002;

source_th.T0 = 37.0;
source_th.Q  = Q_heat;

sonication_sec = 60.0;
dt_therm = 0.5;
kdiff = kWaveDiffusion(kgrid, medium_th, source_th, [], ...
    'PlotSim', false, 'DisplayUpdates', false);
kdiff.takeTimeStep(round(sonication_sec / dt_therm), dt_therm);
T_final     = double(kdiff.T);
cem43_final = double(kdiff.cem43);

% 6C. Quantitative Acoustic & Thermal Targetability Metrics
healthy_mask_roi = body_roi & ~tumor_mask_roi & ~bone_mask_roi & ~logical(bowl_mask);
if ~any(healthy_mask_roi(:))
    healthy_mask_roi = ~tumor_mask_roi & ~bone_mask_roi & ~logical(bowl_mask);
end

p_max_mpa = p_max_3d / 1e6;
safe_max = @(arr, mask, fallback) max([fallback; reshape(arr(mask), [], 1)]);
peak_tumor_mpa   = safe_max(p_max_mpa, tumor_mask_roi, 0.0);
peak_bone_mpa    = safe_max(p_max_mpa, bone_mask_roi, 0.0);
peak_healthy_mpa = safe_max(p_max_mpa, healthy_mask_roi, 0.0);

peak_T_tumor   = safe_max(T_final, tumor_mask_roi, 37.0);
peak_T_bone    = safe_max(T_final, bone_mask_roi, 37.0);
peak_T_healthy = safe_max(T_final, healthy_mask_roi, 37.0);
peak_cem43_tum = safe_max(cem43_final, tumor_mask_roi, 0.0);

[max_p_val, max_idx] = max(p_max_3d(:));
focal_threshold = max_p_val * 0.5;
focal_zone_mask = p_max_3d >= focal_threshold;
focal_voxel_count = nnz(focal_zone_mask);
if focal_voxel_count > 0
    focal_in_tumor_pct = 100.0 * nnz(focal_zone_mask & tumor_mask_roi) / focal_voxel_count;
else
    focal_in_tumor_pct = 0.0;
end

[act_x, act_y, act_z] = ind2sub(size(p_max_3d), max_idx);
actual_focus_pos = [act_x, act_y, act_z];
focal_shift_mm = norm((actual_focus_pos - focus_pos) * dx_mm);

metrics_lines = {
    '=== Quantitative Targetability Metrics ==='
    sprintf('Input Volume:                %s', mat_file)
    sprintf('Peak Pressure (Tumor ROI):   %.4f MPa', peak_tumor_mpa)
    sprintf('Peak Pressure (Bone ROI):    %.4f MPa', peak_bone_mpa)
    sprintf('Peak Pressure (Healthy):     %.4f MPa', peak_healthy_mpa)
    sprintf('-6 dB Focal Zone in Tumor:   %.2f%% (%d / %d voxels)', ...
        focal_in_tumor_pct, nnz(focal_zone_mask & tumor_mask_roi), focal_voxel_count)
    sprintf('Intended Focus (voxels):     [%d, %d, %d]', focus_pos(1), focus_pos(2), focus_pos(3))
    sprintf('Actual Peak (voxels):        [%d, %d, %d] (%.4f MPa)', act_x, act_y, act_z, max_p_val / 1e6)
    sprintf('Focal Shift Distance:        %.2f mm', focal_shift_mm)
    sprintf('--- Bioheat Thermal Metrics (%.0f s Sonication, T0 = 37.0 C) ---', sonication_sec)
    sprintf('Peak Temp (Tumor ROI):       %.2f C (+%.2f C)', peak_T_tumor, peak_T_tumor - 37.0)
    sprintf('Peak Temp (Bone ROI):        %.2f C (+%.2f C)', peak_T_bone, peak_T_bone - 37.0)
    sprintf('Peak Temp (Healthy):         %.2f C (+%.2f C)', peak_T_healthy, peak_T_healthy - 37.0)
    sprintf('Peak Thermal Dose (Tumor):   %.4f CEM43 min', peak_cem43_tum)
    '=========================================='
};

metrics_report = strjoin(metrics_lines, newline);
fprintf('\n%s\n\n', metrics_report);

fid = fopen('metrics_summary.txt', 'w');
if fid ~= -1
    fprintf(fid, '%s\n', metrics_report);
    fclose(fid);
    disp('Saved quantitative metrics to metrics_summary.txt');
else
    warning('Could not open metrics_summary.txt for writing.');
end

% Save 2D Mid-Plane Acoustic & Thermal Slice Summary for Slides
fig_slice = figure('Visible', 'off', 'Color', 'w', 'Position', [100, 100, 1050, 440]);
z_mid = focus_pos(3);

ax1 = subplot(1, 2, 1);
imagesc(squeeze(p_max_mpa(:, :, z_mid))'); axis image;
set(ax1, 'YDir', 'normal', 'XColor', 'k', 'YColor', 'k');
hold on;
if any(tumor_mask_roi(:, :, z_mid), 'all')
    contour(squeeze(double(tumor_mask_roi(:, :, z_mid)))', [0.5 0.5], 'c', 'LineWidth', 1.5);
end
if any(bone_mask_roi(:, :, z_mid), 'all')
    contour(squeeze(double(bone_mask_roi(:, :, z_mid)))', [0.5 0.5], 'w', 'LineWidth', 1.2);
end
cb1 = colorbar; set(cb1, 'Color', 'k'); colormap(ax1, 'hot');
xlabel('X (voxels)', 'Color', 'k'); ylabel('Y (depth, voxels)', 'Color', 'k');
title(sprintf('Peak Pressure [MPa] (Z = %d)', z_mid), 'Color', 'k');

ax2 = subplot(1, 2, 2);
imagesc(squeeze(T_final(:, :, z_mid))'); axis image;
set(ax2, 'YDir', 'normal', 'XColor', 'k', 'YColor', 'k', ...
    'CLim', [37.0, max(38.0, ceil(peak_T_tumor * 10) / 10)]);
hold on;
if any(tumor_mask_roi(:, :, z_mid), 'all')
    contour(squeeze(double(tumor_mask_roi(:, :, z_mid)))', [0.5 0.5], 'w', 'LineWidth', 1.5);
end
if any(bone_mask_roi(:, :, z_mid), 'all')
    contour(squeeze(double(bone_mask_roi(:, :, z_mid)))', [0.5 0.5], '--w', 'LineWidth', 1.2);
end
cb2 = colorbar; set(cb2, 'Color', 'k'); colormap(ax2, 'turbo');
xlabel('X (voxels)', 'Color', 'k'); ylabel('Y (depth, voxels)', 'Color', 'k');
title(sprintf('Temperature [C] after %.0f s (Z = %d)', sonication_sec, z_mid), 'Color', 'k');
exportgraphics(fig_slice, 'FUS_Acoustic_Thermal_Slice.png', 'Resolution', 180);
close(fig_slice);
disp('Saved 2D acoustic & thermal slice summary to FUS_Acoustic_Thermal_Slice.png');

% 7. Live 3D Continuous Wave Propagation + Targetability Visualization
fig3d = figure('Color', [0.06 0.06 0.09], 'Name', '3D Continuous Wave Ultrasound Propagation', 'Position', [150, 100, 900, 680]);

% Plot the Tumor (Magenta)
p1 = patch(isosurface(smooth3(tumor_roi, 'gaussian', 3), 0.4));
set(p1, 'FaceColor', [1.0 0.1 0.35], 'EdgeColor', 'none', 'FaceAlpha', 0.45); hold on;

% Plot Bones/Spine if present in the cropped volume (White/Gray)
if any(bone_roi(:))
    p_bone = patch(isosurface(smooth3(bone_roi, 'gaussian', 3), 0.4));
    set(p_bone, 'FaceColor', [0.85 0.85 0.9], 'EdgeColor', 'none', 'FaceAlpha', 0.35);
end

% Plot the Transducer Bowl (Blue)
p2 = patch(isosurface(double(bowl_mask), 0.5));
set(p2, 'FaceColor', [0.2 0.5 1.0], 'EdgeColor', 'none', 'FaceAlpha', 0.9);

axis equal; axis([1 Nx 1 Ny 1 Nz]); view(45, 20);
set(gca, 'Color', 'k', 'XColor', 'w', 'YColor', 'w', 'ZColor', 'w');
camlight('headlight'); lighting gouraud; grid on;

% Set up MP4 video recorder
v = VideoWriter('Neuroblastoma_3D_Continuous_Wave.mp4', 'MPEG-4');
v.FrameRate = 20;
open(v);

wave_thresh = 0.12e6; 
h_pos = []; h_neg = [];

disp('Playing 3D Continuous Wave Animation...');
for t = 1:3:Nt
    if ~ishandle(fig3d), break; end
    if ishandle(h_pos), delete(h_pos); end
    if ishandle(h_neg), delete(h_neg); end
    
    p_curr = double(p_4d(:, :, :, t));
    
    % Positive pressure wavefronts (Bright Orange-Yellow)
    h_pos = patch(isosurface(p_curr, wave_thresh));
    set(h_pos, 'FaceColor', [1.0 0.75 0.1], 'EdgeColor', 'none', 'FaceAlpha', 0.75);
    
    % Negative pressure rarefaction wavefronts (Cyan)
    h_neg = patch(isosurface(-p_curr, wave_thresh));
    set(h_neg, 'FaceColor', [0.1 0.85 1.0], 'EdgeColor', 'none', 'FaceAlpha', 0.55);
    
    title(sprintf('3D Continuous Wave Propagation (Time: %.1f \\mus / %.1f \\mus)', ...
        kgrid.t_array(t)*1e6, kgrid.t_array(end)*1e6), 'Color', 'w', 'FontSize', 12);
    drawnow;
    writeVideo(v, getframe(fig3d));
end

% Clean up transient wave shells and display final -6dB Focal Zone
if ishandle(h_pos), delete(h_pos); end
if ishandle(h_neg), delete(h_neg); end

p3 = patch(isosurface(smooth3(p_max_3d), focal_threshold));
set(p3, 'FaceColor', [1.0 0.6 0.1], 'EdgeColor', 'none', 'FaceAlpha', 0.7);
title('3D Targetability: Therapeutic Focus on Neuroblastoma', 'Color', 'w', 'FontSize', 12);
legend([p1, p2, p3], {'Abdominal Tumor', 'FUS Transducer', '-6dB Ultrasound Focus'}, ...
    'TextColor', 'w', 'Color', [0.15 0.15 0.2], 'Location', 'northwest');
drawnow;

% Hold final frame for 2 seconds in the video
for k = 1:40
    writeVideo(v, getframe(fig3d));
end
close(v);
rotate3d on;
disp('Saved 3D continuous wave animation to Neuroblastoma_3D_Continuous_Wave.mp4!');