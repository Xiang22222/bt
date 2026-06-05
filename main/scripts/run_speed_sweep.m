%======================================================================
%> @file run_speed_sweep.m
%> @brief Run run_from_config automatically at multiple target speeds.
%>
%> @details
%> Iterates over SPEEDS (m/s), sets targetspeed_override, and calls
%> run_from_config for each speed. script3D preserves this override and
%> running3D uses it when adding the collocation speed variable.
%>
%> Usage:
%>   run_speed_sweep
%======================================================================

close all
clc

%% User settings
SPEEDS = [   2.5];

%% Paths and config
filePath = fileparts(mfilename('fullpath'));
path2repo = fullfile(filePath, '..');
addpath(genpath(fullfile(path2repo, 'BioMAC-Sim-Toolbox')));
addpath(filePath);

%% Log file
logDir = fullfile(filePath, '..', 'SimResult_Extraction');
if ~exist(logDir, 'dir')
    mkdir(logDir);
end
logFile = fullfile(logDir, ['speed_sweep_log_' datestr(now, 'yyyymmdd_HHMMSS') '.txt']);
fid = fopen(logFile, 'w');
if fid == -1
    error('Failed to open log file: %s', logFile);
end
fprintf(fid, 'Speed sweep started: %s\n', datestr(now));
fprintf(fid, 'Target speeds: %s m/s\n\n', mat2str(SPEEDS));

%% Outer loop: target speeds
allResults = {};

for si = 1:length(SPEEDS)
    targetspeed_override = SPEEDS(si); %#ok<NASGU>
    assignin('base', 'targetspeed_override', SPEEDS(si));

    if SPEEDS(si) >= 2.0
        speedTag_label = 'run';
    else
        speedTag_label = 'walk';
    end

    fprintf('\n========================================\n');
    fprintf('TARGET SPEED: %.1f m/s  (%s)\n', SPEEDS(si), speedTag_label);
    fprintf('========================================\n');
    fprintf(fid, '\n========================================\n');
    fprintf(fid, 'TARGET SPEED: %.1f m/s  (%s)\n', SPEEDS(si), speedTag_label);
    fprintf(fid, '========================================\n');

    % Save sweep-workspace variables before calling run_from_config.
    % run_from_config starts with clearvars, which would erase these from
    % the shared (script) workspace.  The sweep_* names are explicitly
    % preserved by run_from_config's clearvars exception list.
    sweep_fid       = fid;
    sweep_logFile   = logFile;
    sweep_allResults = allResults;
    sweep_SPEEDS    = SPEEDS;
    sweep_si        = si;
    sweep_filePath  = filePath;
    sweep_path2repo = path2repo;

    tic;
    try
        run_from_config;
        status = 'Completed';
    catch ME
        status = ['ERROR: ' ME.message];
        fprintf('  Error: %s\n', ME.message);
    end

    % Restore sweep-workspace variables (run_from_config's clearvars
    % replaced them with its own local variables).
    fid        = sweep_fid;
    logFile    = sweep_logFile;
    allResults = sweep_allResults;
    SPEEDS     = sweep_SPEEDS;
    si         = sweep_si;
    filePath   = sweep_filePath;
    path2repo  = sweep_path2repo;
    clearvars sweep_fid sweep_logFile sweep_allResults sweep_SPEEDS sweep_si sweep_filePath sweep_path2repo;

    elapsed = toc;
    fprintf('  Result: %s (%.1fs)\n', status, elapsed);
    fprintf(fid, '  Status: %s | Runtime: %.1fs\n', status, elapsed);

    allResults{end+1} = struct( ...
        'speed', SPEEDS(si), ...
        'status', status, ...
        'runtime', elapsed); %#ok<SAGROW>
end % speed loop

% Remove the override from the base workspace when done
evalin('base', 'clear targetspeed_override');

%% Summary
fprintf('\n========================================\n');
fprintf('SWEEP SUMMARY\n');
fprintf('========================================\n');
fprintf(fid, '\n========================================\n');
fprintf(fid, 'SWEEP SUMMARY\n');
fprintf(fid, '========================================\n');

for j = 1:length(allResults)
    r = allResults{j};
    line = sprintf('Speed %.1f m/s | %s | %.1fs\n', ...
                   r.speed, r.status, r.runtime);
    fprintf('%s', line);
    fprintf(fid, '%s', line);
end

fprintf(fid, '\nSweep completed: %s\n', datestr(now));
fclose(fid);
fprintf('\nLog saved to: %s\n', logFile);
