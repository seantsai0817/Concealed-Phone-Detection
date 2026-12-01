%% 
close all
clear

% Filepath parameters
% Open a file selection dialog box
[dataName, fileName] = uigetfile('*.bin', 'Select the Radar Data File');

% Check if the user pressed Cancel
if isequal(dataName,0)
   disp('User selected Cancel');
   return;
end

% Construct the full file path
% Note: fileName holds the folder path, dataName holds the file name
filePath = fullfile(fileName, dataName);

% Soft-variables that seem to not change
handles.locked_parameters.num_samples = 1024; % number of frequency data points
% handles.locked_parameters.fftSize = handles.locked_parameters.num_samples * handles.locked_parameters.fft_padding_factor; % fft size
handles.locked_parameters.guard_band = 4; % number of guard samples for each freq sweep
handles.locked_parameters.SPEED_OF_LIGHT = 299698652.321823; % in m/s
handles.locked_parameters.bandwidth = 550e6; % in Hz
handles.locked_parameters.discard_ind = 150; % initial sample discard
handles.locked_parameters.fft_padding_factor = 4;
handles.locked_parameters.fftSize = handles.locked_parameters.num_samples * handles.locked_parameters.fft_padding_factor; % fft size

% Hard coded based off of data capture
% handles.locked_parameters.el_deg_val = (7.50:-0.25:-7.25) + 45; % in degrees
handles.locked_parameters.el_deg_val = (10.0:-0.25:-9.75) + 45; % in degrees
handles.locked_parameters.az_deg_val = 60:-0.25:(-120+0.25); % in degrees
handles.locked_parameters.pulses_per_scan = numel(handles.locked_parameters.az_deg_val);
handles.locked_parameters.height_above_ground = 1.5; % in meters


% Boundaries of each scan
handles.locked_parameters.scan(1).min = 26*handles.locked_parameters.pulses_per_scan;
handles.locked_parameters.scan(1).max = 106*handles.locked_parameters.pulses_per_scan-1;
handles.locked_parameters.scan(2).min = 120*handles.locked_parameters.pulses_per_scan;
handles.locked_parameters.scan(2).max = 200*handles.locked_parameters.pulses_per_scan-1;
handles.locked_parameters.scan(3).min = 210*handles.locked_parameters.pulses_per_scan;
handles.locked_parameters.scan(3).max = 290*handles.locked_parameters.pulses_per_scan-1;
handles.locked_parameters.scan(4).min = 304*handles.locked_parameters.pulses_per_scan;
handles.locked_parameters.scan(4).max = 384*handles.locked_parameters.pulses_per_scan-1;

handles.locked_parameters.bytes_per_int16 = 2;
handles.locked_parameters.bytes_per_double = 8;
handles.locked_parameters.samples_per_freqsweep = ...
    handles.locked_parameters.num_samples+handles.locked_parameters.guard_band;

handles.file_location.filepath  = filePath;
param = handles.locked_parameters;
for scan_idx = 1:4
    filelength_offset = param.samples_per_freqsweep...
        *(param.scan(scan_idx).min - 1)*param.bytes_per_int16;
    handles.data.header.scan(scan_idx).scan_filelength = (param.scan(scan_idx).max...
        - param.scan(scan_idx).min + 1)*param.samples_per_freqsweep...
        *param.bytes_per_int16/param.bytes_per_double;
    
    fid = fopen(handles.file_location.filepath);
    fseek(fid, filelength_offset, 'bof'); % offset to the first byte of the param.scan
    handles.data.raw_data(scan_idx).raw_data ...
        = typecast(fread(fid, handles.data.header.scan(scan_idx).scan_filelength, 'double'), 'int16');
    fclose(fid);
    
    if isempty(handles.data.raw_data(scan_idx).raw_data)
        handles.ready_states.data_loaded = 0;
        set(handles.load_data_button, 'BackgroundColor', [0.941176470588235, 0.941176470588235, 0.941176470588235]);
        
        msgbox('Selected file is empty (i.e., it contains no data).', 'Empty File', 'Error', 'modal')
    end
    handles.data.raw_data(scan_idx).raw_data = reshape(handles.data.raw_data(scan_idx).raw_data, param.samples_per_freqsweep, []);
%         handles.data.header.center_freq = handles.file_location.file_name(end-10:end-6);
    
    if ~isempty(handles.data.raw_data(scan_idx).raw_data)
    % remove the guard band and discard data from each freq sweep.
    data.file.initial_data(scan_idx).initial_data = handles.data.raw_data(scan_idx).raw_data((handles.locked_parameters.guard_band+handles.locked_parameters.discard_ind):end,:);
    end

    % perform data.header.range calculations for filtering
    data.header.range(scan_idx).range_res = handles.locked_parameters.SPEED_OF_LIGHT/(2*handles.locked_parameters.bandwidth*size(data.file.initial_data(scan_idx).initial_data,1)/handles.locked_parameters.num_samples); % in m
    data.header.range(scan_idx).range = (0:handles.locked_parameters.fftSize/2-1)*(data.header.range(scan_idx).range_res * size(data.file.initial_data(scan_idx).initial_data,1)/handles.locked_parameters.fftSize);
    % only 875 freq pts are used, not all 1024!
    
    if ~isempty(data.file.initial_data(scan_idx).initial_data)
        data.file.filt_data_freq(scan_idx).filt_data_freq = reshape(data.file.initial_data(scan_idx).initial_data, size(data.file.initial_data(scan_idx).initial_data,1), handles.locked_parameters.pulses_per_scan, []);
    end

end

%% View the Range Data
scan_idx = 4; % set to a value between 1-4
% data_if = (double(data.file.filt_data_freq(scan_idx).filt_data_freq);
data_if = 0.25.*(flip(double(data.file.filt_data_freq(1).filt_data_freq),3) +...
            double(data.file.filt_data_freq(2).filt_data_freq) + ...
            flip(double(data.file.filt_data_freq(3).filt_data_freq),3) + ...
            double(data.file.filt_data_freq(4).filt_data_freq));
[Nf,Na,Ne] = size(data_if); % the experimental data has been reshaped into its 3D scan form

% --- Hamming window before the FFT --------------------------------------
% This is the one processing step ACTI_gui does (filter_data.m) that this
% script was missing.  Without it the FFT uses an implicit rectangular
% window, whose -13 dB sidelobes smear every strong return across all range
% bins.  Measured on 20260902_164143_300_data.bin, 2.7-6 m, az +/-40 deg:
%   no window : noise floor 93.5 dB, peak-to-median contrast 35.8 dB
%   Hamming   : noise floor 72.7 dB, peak-to-median contrast 51.6 dB
% i.e. the floor drops ~21 dB and the target stops being buried in it.
range_window = (0.54 - 0.46*cos(2*pi/(Nf-1).*(0:(Nf-1)))).';
data_if = data_if .* range_window;
% ------------------------------------------------------------------------

% Perform range compression on the real data
data_rc = fft(data_if,handles.locked_parameters.fftSize,1); %[fftSize,Na,Ne]
data_rc = data_rc(1:handles.locked_parameters.fftSize/2,:,:); % remove replicated part of range profile

% extract 3D scan parameters
range_bins = data.header.range(scan_idx).range; %[m]
az_bins_raw = handles.locked_parameters.az_deg_val; %[deg]
if mod(scan_idx,2)
    el_bins_raw = (handles.locked_parameters.el_deg_val); %[deg]
else
    el_bins_raw = fliplr(handles.locked_parameters.el_deg_val); %[deg]
end

% get radar scan positions and correct for scan pattern
[az_bins, el_bins] = ACTI_Beam_Steer_JR_Sean(el_bins_raw, az_bins_raw, [0;12;0], [0;0;0],false);

az_bins = az_bins.';
az_bins = reshape(az_bins, [1, size(data_rc,2), size(data_rc,3)]);
el_bins = el_bins.';
el_bins = reshape(el_bins, [1, size(data_rc,2), size(data_rc,3)]);

az_bins_all = repmat(az_bins, [length(range_bins),1, 1]);
el_bins_all = repmat(el_bins, [length(range_bins),1, 1]);

range_bins_all = repmat(range_bins', [1, size(data_rc,2), size(data_rc,3)]);

% % Convert to cartesian coordinates
% [xs,ys,zs] = sph2cart(az_bins_all, el_bins_all, range_bins_all);
% zs =zs + handles.locked_parameters.height_above_ground;

% %% Plot the Radar Point Cloud
% intensity = abs(data_rc(:)) ./ max(abs(data_rc(:)));
% xyz = [xs(:),ys(:),zs(:)];
% 
% % apply range filter
% range_idx = sqrt(xs(:).^2 + ys(:).^2 + zs(:).^2) <= 20;
% intensity_filt = intensity(range_idx);
% xyz_filt = xyz(range_idx,:);
% 
% height_idx = xyz_filt(:,3) <= 10;
% intensity_filt = intensity_filt(height_idx);
% xyz_filt = xyz_filt(height_idx,:);
% 
% range_idx2 = sqrt(xyz_filt(:,1).^2 + xyz_filt(:,2).^2 + xyz_filt(:,3).^2) >=1;
% intensity_filt = intensity_filt(range_idx2);
% xyz_filt = xyz_filt(range_idx2,:);

% ptc = pointCloud(xyz_filt,'Intensity',intensity_filt);
% 
% % Display
% figure()
% pcshow(ptc)
% xlabel('X'); ylabel('Y'); zlabel('Z');
% title('Point Cloud')
% axis equal

%% Plot cartesian projection
data_mag = abs(data_rc);
range_idx = range_bins <=5 & range_bins >=3;
az_idx = az_bins_raw <= 40 & az_bins_raw >= -40;
data_mag_filt = data_mag(range_idx,az_idx,:);
az_bins_filt = az_bins_all(range_idx,az_idx,:);
el_bins_filt = el_bins_all(range_idx,az_idx,:);
range_bins_filt = range_bins_all(range_idx,az_idx,:);

[xs,ys,zs] = sph2cart(az_bins_filt, el_bins_filt, range_bins_filt);
zs =zs + handles.locked_parameters.height_above_ground;

intensity = 20.*log10((data_mag_filt(:)) ./ max(data_mag_filt(:)));
xyz = [xs(:),ys(:),zs(:)];

intensity_idx = intensity >= -35; %dB -28
intensity_filt = intensity(intensity_idx);
xyz_filt = xyz(intensity_idx,:);

ptc = pointCloud(xyz_filt,'Intensity',intensity_filt);

% Display
figure()
pcshow(ptc)
xlabel('X'); ylabel('Y'); zlabel('Z');
title('Point Cloud')
axis equal
% Left/right handedness: sph2cart puts +azimuth at +y, but ACTI_gui draws
% the scene with the y axis reversed (plot_data.m does this after both its
% plot3 and its voxel patches).  Without this line the cloud is mirrored
% left-for-right compared with the GUI.
set(gca,'ydir','reverse')

% data_proj = squeeze(max(abs(data_mag_filt),[],1));
data_proj = squeeze(mean(abs(data_mag_filt),1));

figure;
imagesc(az_bins_raw,el_bins_raw,flipud((data_proj).'))
colormap("turbo")
colorbar()

%% Restructure Data Into Complex Format
% complex_data_p1 = 0.5.*(flip(double(data.file.filt_data_freq(1).filt_data_freq),3) + double(data.file.filt_data_freq(4).filt_data_freq));
complex_data_p1 = data_if;

data_p1_fft = fft(complex_data_p1,handles.locked_parameters.fftSize,1);

ra_heatmap = 20.*log10(abs(data_p1_fft(:,:,40)));

figure();
plot(complex_data_p1(:,310,40))
title("Data Profile")

figure();
plot(abs(data_p1_fft(:,310,40)))
title("Range Profile")

figure();
imagesc((ra_heatmap))
colormap("turbo")
colorbar();
title("Range-Angle Heatmap")









% % Read the binary data from the specified file
% fileID = fopen(filePath, 'rb');
% data = fread(fileID, 'float'); % Adjust data type as necessary
% fclose(fileID);
% 
% disp(size(data))