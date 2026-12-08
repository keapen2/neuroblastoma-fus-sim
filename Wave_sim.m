% =========================================================================
% 3D k-Wave Focused Ultrasound Targetability Simulation (Continuous Wave)
% =========================================================================
clearvars; close all; clc;
disp('Loading Organic Digital Twin...');
load('kwave_digital_twin_highres.mat');

% 1. Permute Python arrays (Z, Y, X) to standard MATLAB coordinates (X, Y, Z)
c_full    = permute(double(sound_speed), [3, 2, 1]);
rho_full  = permute(double(density), [3, 2, 1]);
mask_full = permute(double(tumor_mask), [3, 2, 1]);

% 2. Crop a 64x64x64 Volume Around the Main Abdominal Tumor
x_range = 60:123;   % Left-Right bounds
y_range = 60:123;   % Depth bounds
z_range = 100:163;  % Height bounds covering the big tumor
Nx = 64; Ny = 64; Nz = 64;

% Calculate real-world spacing based on the Python export (dx_mm)
dx = dx_mm * 1e-3; dy = dx; dz = dx; 
kgrid = kWaveGrid(Nx, dx, Ny, dy, Nz, dz);
medium.sound_speed = c_full(x_range, y_range, z_range);
medium.density     = rho_full(x_range, y_range, z_range);
tumor_roi          = mask_full(x_range, y_range, z_range);

% 3. Find the center of the tumor to set as the acoustic target
[tx, ty, tz] = ind2sub(size(tumor_roi), find(tumor_roi > 0));
if isempty(tx)
    focus_pos = [32, 32, 32];
else
    focus_pos = round([mean(tx), mean(ty), mean(tz)]);
end

% 4. Place a Focused Ultrasound (FUS) Transducer Outside the Body
transducer_pos = [focus_pos(1), 8, focus_pos(3)];
radius_of_curvature = 28; % Focal length
diameter = 25;            % Transducer aperture width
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
    'PMLInside', true, ...
    'PMLSize', 8, ...
    'PlotPML', false, ...
    'PlotLayout', false, ...
    'PlotSim', false, ...
    'DataCast', 'single');

p_max_3d = reshape(sensor_data.p_max, [Nx, Ny, Nz]);
Nt = size(sensor_data.p, 2);
p_4d = reshape(sensor_data.p, [Nx, Ny, Nz, Nt]);

% 7. Live 3D Continuous Wave Propagation + Targetability Visualization
fig3d = figure('Color', [0.06 0.06 0.09], 'Name', '3D Continuous Wave Ultrasound Propagation', 'Position', [150, 100, 900, 680]);

% Plot the Tumor (Magenta)
p1 = patch(isosurface(smooth3(tumor_roi, 'gaussian', 3), 0.4));
set(p1, 'FaceColor', [1.0 0.1 0.35], 'EdgeColor', 'none', 'FaceAlpha', 0.45); hold on;

% Plot Bones/Spine if present in the cropped volume (White/Gray)
bone_roi = double(medium.sound_speed > 2000);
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

focal_threshold = max(p_max_3d(:)) * 0.5;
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