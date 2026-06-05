%======================================================================
%> @file run_from_config.m
%> @brief Run script3D using JSON configuration file
%> @details
%> Reads configs/run_config.json and runs script3D for each enabled config.
%> Results are saved to a log file.
%======================================================================

% Preserve targetspeed_override AND any sweep_* variables set by the
% calling script (e.g. run_speed_sweep) so its workspace survives.
clearvars -except targetspeed_override sweep_fid sweep_logFile sweep_allResults sweep_SPEEDS sweep_si sweep_filePath sweep_path2repo
close all
clc
%"Optimal Solution Found" (exit code 0)
%"Solved To Acceptable Level" (exit code 1)
%"Maximum Iterations Exceeded" (exit code -1)
%"Restoration Failed" (exit code -2)
%% Load config
filePath = fileparts(mfilename('fullpath'));
path2repo = fullfile(filePath, '..');

% Add LOCAL BioMAC-Sim-Toolbox (writable copy) to the TOP of the path
% so it takes priority over the shared read-only version at ud80oxez.
addpath(genpath(fullfile(path2repo, 'BioMAC-Sim-Toolbox')));
addpath(filePath);  % adds scripts/ (must come after genpath to shadow toolbox examples)
configPath = fullfile(filePath, '..', 'configs', 'run_config.json');
config = jsondecode(fileread(configPath));


% Create log file
logDir = fullfile(filePath, '..', 'SimResult_Extraction');
if ~exist(logDir, 'dir')
    mkdir(logDir);
end
logFile = fullfile(logDir, ['run_log_' datestr(now, 'yyyymmdd_HHMMSS') '.txt']);
fprintf('Attempting to create log file: %s\n', logFile);
fid = fopen(logFile, 'w');
if fid == -1
    error('Failed to open log file: %s. Directory exists: %d, Writable: %d. Check permissions.', ...
          logFile, exist(logDir, 'dir'), exist(logDir, 'writable'));
end
fprintf(fid, 'Run started: %s\n', datestr(now));
if exist('targetspeed_override', 'var')
    fprintf(fid, 'Target speed: %.2f m/s\n', targetspeed_override);
end
fprintf(fid, '\n');

%% Run enabled configurations
runResults = {};
for configIdx = 1:length(config.runs)
    % configIdx is used as the loop variable deliberately: script3D.m's
    % clearvars preserves 'configIdx', so iterating with this name prevents
    % the loop variable from being clobbered (and becoming MATLAB's built-in
    % imaginary unit i = 0+1i) when script3D runs its clearvars.
    run_cfg = config.runs(configIdx);
    if ~run_cfg.enabled
        continue;
    end
    
    fprintf('\n=== Running config %d: nDimVae=%d, modeltype=%s ===\n', configIdx, run_cfg.nDimVae, run_cfg.modeltype);
    fprintf(fid, 'Config %d: nDimVae=%d, modeltype=%s, folder=%s, pymodule=%s\n', configIdx, run_cfg.nDimVae, run_cfg.modeltype, run_cfg.vaemodel_folder, run_cfg.pymodule);
    
    tic;
    try
            % Reload Python modules to pick up any changes (force reload)
            % Canonical set: vaemodel, vaemodel_nll, vaemodel_sf_A/B/C
            pymodules_to_reload = {'vaemodel', 'vaemodel_nll', ...
                                   'vaemodel_sf_A', 'vaemodel_sf_B', 'vaemodel_sf_C'};
            for k = 1:length(pymodules_to_reload)
                try
                    py.importlib.reload(py.importlib.import_module(pymodules_to_reload{k}));
                catch
                    % Module not loaded yet, will be loaded fresh
                end
            end
            
            % Set configIdx in base workspace and run script3D.
            % (script3D's clearvars preserves configIdx, so the loop
            %  variable survives the call.)
            assignin('base', 'configIdx', configIdx);
            solverStatus = NaN;  % Initialize before running
            script3D;  % Run the script directly
            
            % Get solver status from solverStatus variable (set by script3D)
            if exist('solverStatus', 'var') && ~isnan(solverStatus)
                exitStatus = solverStatus;
                switch exitStatus
                    case 0
                        status = 'Optimal Solution Found';
                    case 1
                        status = 'Solved To Acceptable Level';
                    case 2
                        status = 'Infeasible Problem Detected';
                    case -1
                        status = 'Maximum Iterations Exceeded';
                    case -2
                        status = 'Restoration Failed';
                    case -3
                        status = 'Error In Step Computation';
                    otherwise
                        status = sprintf('Exit code: %d', exitStatus);
                end
            else
                status = 'Completed (status unknown)';
            end
            
            runResults{length(runResults)+1} = struct('configIdx', configIdx, 'nDimVae', run_cfg.nDimVae, 'modeltype', run_cfg.modeltype, 'pymodule', run_cfg.pymodule, 'status', status, 'runtime', toc);
            fprintf('Result: %s (%.1fs)\n', status, toc);
            fprintf(fid, '  pymodule: %s\n  Status: %s\n  Runtime: %.1f seconds\n\n', run_cfg.pymodule, status, toc);
        catch ME
            runResults{length(runResults)+1} = struct('configIdx', configIdx, 'nDimVae', run_cfg.nDimVae, 'modeltype', run_cfg.modeltype, 'pymodule', run_cfg.pymodule, 'status', ['ERROR: ' ME.message], 'runtime', toc);
            fprintf('Error: %s\n', ME.message);
            fprintf(fid, '  pymodule: %s\n  ERROR: %s\n  Runtime: %.1f seconds\n\n', run_cfg.pymodule, ME.message, toc);
        end
        
        % Clear configIdx from base workspace to avoid affecting next iteration
        evalin('base', 'clear configIdx');
end

%% Print summary
fprintf('\n========================================\n');
fprintf('SUMMARY\n');
fprintf('========================================\n');
fprintf(fid, '\n========================================\n');
fprintf(fid, 'SUMMARY\n');
fprintf(fid, '========================================\n');

for ri = 1:length(runResults)
    r = runResults{ri};
    fprintf('Config %d - nDimVae=%d (%s, pymodule=%s): %s (%.1fs)\n', r.configIdx, r.nDimVae, r.modeltype, r.pymodule, r.status, r.runtime);
    fprintf(fid, 'Config %d - nDimVae=%d (%s, pymodule=%s): %s (%.1fs)\n', r.configIdx, r.nDimVae, r.modeltype, r.pymodule, r.status, r.runtime);
end

fprintf(fid, '\nRun completed: %s\n', datestr(now));
fclose(fid);

% Copy log into each config-specific SimResult_Extraction subfolder so the
% log is co-located with the .mat results. The folder tag mirrors the logic
% in script3D.m (resultFolderTag + optional _speed<X>p<Y>).
for ii = 1:length(runResults)
    r = runResults{ii};
    rc = config.runs(r.configIdx);
    if rc.useVAE
        ftag = [char(rc.vaemodel_folder) '__' char(rc.pymodule)];
    else
        ftag = [char(rc.vaemodel_folder) '_novae'];
    end
    if exist('targetspeed_override', 'var')
        speedStr = strrep(sprintf('%.1f', targetspeed_override), '.', 'p');
        ftag = [ftag '_speed' speedStr];
    end
    destDir = fullfile(path2repo, 'SimResult_Extraction', ftag);
    if ~exist(destDir, 'dir')
        mkdir(destDir);
    end
    [~, lname, lext] = fileparts(logFile);
    destFile = fullfile(destDir, [lname lext]);
    if ~strcmp(logFile, destFile)
        copyfile(logFile, destFile);
    end
end

fprintf('\nLog saved to: %s\n', logFile);
