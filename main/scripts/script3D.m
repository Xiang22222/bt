%======================================================================
%> @file IntroductionExamples/script3D.m
%> @brief Script to start working with the Bio-Sim-Toolbox for 3D models
%> @example
%> @details
%> This is a script which you can use if you work with our code for the
%> first time. The settings are based on the following paper:
%> Nitschke, M., Dorschky, E., Heinrich, D., Schlarb, H., Eskofier, B. M.,
%> Koelewijn, A. D., & van den Bogert, A. J. (2020). Efficient trajectory
%> optimization for curved running using a 3D musculoskeletal model with
%> implicit dynamics. Scientific reports, 10(1), 17655.
%>
%> Usage:
%>   Edit configs/run_config.json to set:
%>     - nDimVae: Dimension of VAE latent space
%>     - useVAE: true/false to enable/disable VAE prior
%>     - vaemodel_folder: Folder containing .pth checkpoint: "model_epoch100" or "model_nll"
%>     - modeltype: Model type subfolder (e.g., "q_qdot")
%>     - pymodule: (optional) Python module to use : "vaemodel", "vaemodel_nll", "vaemodel_sf_A", "vaemodel_sf_B", or "vaemodel_sf_C"
%>   Then set configIdx (1-based index) and run this script.
%>   Results are saved to: OCPresults/IntroductionExamples/<vaemodel_folder>__<pymodule>/
%>
%> @author Marlies Nitschke, Anne Koelewijn
%> @date September, 2024
%======================================================================

% ========== CONFIG INDEX - EDIT THIS ==========
% Set which config to run (1-based index into run_config.json)
if ~exist('configIdx', 'var')
    configIdx = 1;  % Default to first config
end

% Clear all except configIdx and variables from run_from_config
clearvars -except configIdx runResults fid logFile solverStatus targetspeed_override
close all
clc

%% Settings

% Load settings from JSON config
filePath = fileparts(mfilename('fullpath'));
configPath = fullfile(filePath, '..', 'configs', 'run_config.json');
config = jsondecode(fileread(configPath));
run_cfg = config.runs(configIdx);

useVAE = run_cfg.useVAE;
nDimVae = run_cfg.nDimVae;
vaemodel_folder = run_cfg.vaemodel_folder;
modeltype = run_cfg.modeltype;

% Optional per-run Python-module specification (REQUIRED when useVAE=true).
% Valid options: vaemodel, vaemodel_nll, vaemodel_sf_A, vaemodel_sf_B, vaemodel_sf_C
if isfield(run_cfg, 'pymodule') && ~isempty(run_cfg.pymodule)
    pymodule_override = char(run_cfg.pymodule);
else
     error('pymodule must be specified in run_config.json. Valid options: vaemodel, vaemodel_nll, vaemodel_sf_A, vaemodel_sf_B, vaemodel_sf_C');
end

fprintf('\n=== Config %d: nDimVae=%d, modeltype=%s, folder=%s ===\n', configIdx, nDimVae, modeltype, vaemodel_folder);

% Path to your repository
path2repo = [filePath filesep '..' filesep];

% Add LOCAL BioMAC-Sim-Toolbox (writable copy) to the TOP of the path
% so it takes priority over the shared read-only version at ud80oxez.
addpath(genpath(fullfile(path2repo, 'BioMAC-Sim-Toolbox')));
addpath(filePath);  % ensure scripts/ shadows toolbox examples (standing3D, running3D)

% Fixed settings
dataFolder     = '../BioMAC-Sim-Toolbox/data/IntroductionExamples';    % Relative from the path of the repository
dataFile       = 'running_3D.mat';               % Straight running data used in 2020 paper
dataFileCurved = 'curvedRunning_3D.mat';         % Curved running data used in 2020 paper
modelFile      = 'gait3d_pelvis213.osim';        % Name of our default model
resultFolder   = 'OCPresults/IntroductionExamples'; % Relative from the path of the repository

% base path where VAE models are stored (relative to repo)
vaemodel_basepath = fullfile(path2repo, 'result', vaemodel_folder);

% ─────────────────────────────────────────────────────────────────────────
% Available VAE-prior strategies (set via "pymodule" in configs/run_config.json):
%
%   Strategy A  (vaemodel_sf_A)   – Per-group data-driven scaling.
%                                   result_scale[group] = min(σ_group)
%                                   computed from the saved StandardScaler
%                                   at init time. Per-group, data-driven,
%                                   no per-sample uncertainty.
%
%   Strategy B  (vaemodel_sf_B)   – Group-uniform inverse-RMS weighting.
%                                   Run scripts/compute_invrms_weights.py
%                                   ONCE per (folder, model_type); it does
%                                   forward passes on the training set,
%                                   computes rms_group = sqrt(mean(
%                                   (x[group] - x_hat[group])^2)) in
%                                   ORIGINAL physical units, and writes
%                                   invrms_<dim>.pkl next to the checkpoint.
%                                   At inference time:
%                                       result_scale[group] = 1.0 / rms_group
%                                   so that on the training set every group
%                                   contributes equally to total reconstruction
%                                   error. Per-group, data-driven, no per-sample
%                                   uncertainty.
%
%   Strategy C  (vaemodel_sf_C)   – Per-feature inverse-std weighting.
%                                   result_scale[i] = 1/σᵢ where σᵢ is the
%                                   standard deviation of feature i from the
%                                   StandardScaler. Provides feature-level
%                                   data-driven weighting, no per-sample
%                                   uncertainty.
%
%   Strategy D  (vaemodel)        – Original baseline. MSE prior trained on
%                                   z-scored inputs; result_scale uses
%                                   hard-coded magic numbers (1, 10, 27/4,
%                                   27/2, 1/10) per group. No data-driven
%                                   weighting.
%
%   Strategy E  (vaemodel_nll)    – Heteroscedastic NLL prior. Decoder
%                                   outputs (μ_θ(z), σ_θ(z)) so each sample
%                                   has its own per-feature uncertainty.
%                                   Requires retrained checkpoints in
%                                   result/model_nll/<model_type>/.
% ─────────────────────────────────────────────────────────────────────────

% Decide which Python module to use (must be specified in JSON)
vaemodel_pymodule = pymodule_override;


% Build a result-folder tag that uniquely identifies (folder, pymodule)
% so a model_epoch100+vaemodel_sf_A run is stored separately from a model_epoch100+vaemodel run.
if useVAE
    resultFolderTag = [vaemodel_folder '__' pymodule_override];
else
    resultFolderTag = [vaemodel_folder '_novae'];
end
if useVAE
    resultFolder = [resultFolder filesep resultFolderTag];
else
    resultFolder = [resultFolder filesep vaemodel_folder '_novae'];
end
% Append speed tag to result folder when running a speed sweep.
if evalin('base', 'exist(''targetspeed_override'', ''var'')')
    speedStr = strrep(sprintf('%.1f', evalin('base', 'targetspeed_override')), '.', 'p');
    resultFolder    = [resultFolder '_speed' speedStr];
    resultFolderTag = [resultFolderTag '_speed' speedStr];
end

latent_size = 24;

if useVAE
    % Construct full path to VAE model files
    % modeltype is loaded from JSON config
    
    % Check if modeltype subfolder exists, otherwise use root folder
    modeltypeFolder = fullfile(vaemodel_basepath, char(modeltype));
    if exist(modeltypeFolder, 'dir')
        % Standard path: basepath/modeltype/files
        vaeParams.modelPath = fullfile(modeltypeFolder, strcat('BiomechPriorVAE_best_',string(nDimVae),'.pth')); 
        vaeParams.scalerPath = fullfile(modeltypeFolder, strcat('scaler_',string(nDimVae),'.pkl'));
    else
        error('Modeltype folder not found: %s', modeltypeFolder);
    end
    resultFolder = [resultFolder filesep char(modeltype)];
    
    % Directory of the script
    vaeParams.pythonPath = filePath;
    
    vaeParams.numDofs = nDimVae; %excluding pelvis
    vaeParams.latentDim = latent_size;
    vaeParams.hiddenDim = 512;
    vaeParams.device = 'cpu';
    vaeParams.weight = 1e3;
    vaeParams.pymodule = vaemodel_pymodule; % Python module: vaemodel, vaemodel_nll, or vaemodel_sf_A/B/C

    fprintf('VAE objective enabled\n')
else
    fprintf('VAE objective disabled\n')
end


%% Initalization
% Get date
dateString = datestr(now, 'yyyy_mm_dd_HH_MM');

% Get absolute file names
resultFileStanding      = [path2repo,filesep,resultFolder,filesep,dateString,'_', int2str(nDimVae),'_', 'dot','_', mfilename,'_standing'];
resultFileRunning       = [path2repo,filesep,resultFolder,filesep,dateString,'_', int2str(nDimVae),'_', 'dot','_', mfilename,'_running'];
resultFileCurvedRunning = [path2repo,filesep,resultFolder,filesep,dateString,'_', int2str(nDimVae),'_', 'dot','_', mfilename,'_curvedRunning'];

dataFileCurved          = [path2repo,filesep,dataFolder,  filesep,dataFileCurved];

% Create resultfolder if it does not exist
if ~exist([path2repo,filesep,resultFolder], 'dir')
    mkdir([path2repo,filesep,resultFolder]);
end


%% Standing: Simulate standing with minimal effort without tracking data for one point in time (static)
% Create an instane of our 3D model class using the default settings
model = Gait3d(modelFile);
% => We use a mex function for some functionality of the model. This was
% automatically initialized with the correct settings for the current
% model. (see command line output)

if useVAE
    standingVAE = vaeParams;
    % Call IntroductionExamples.standing3D() to specify the optimizaton problem
    % => Have a look into it ;)
    problemStanding = standing3D(model, resultFileStanding, standingVAE);
else
    problemStanding = standing3D(model, resultFileStanding);
end

% Create an object of class solver. We use most of the time the IPOPT here.
solver = IPOPT();

% Change settings of the solver
solver.setOptionField('tol', 1e-4); % 0.0000001
solver.setOptionField('constr_viol_tol', 1e-3); % 0.000001
solver.setOptionField('dual_inf_tol', 1e-4);
solver.setOptionField('acceptable_tol', 1e-4);
solver.setOptionField('print_level', 3);  % Reduce output (0=none, 3=minimal, 5=verbose)
%solver.setOptionField('max_iter',2)

% Solve the optimization problem
resultStanding = solver.solve(problemStanding);

% Save the result
resultStanding.save(resultFileStanding);

% To plot the result we have to extract the states x from the result vector X
x = resultStanding.X(resultStanding.problem.idx.states);

% Now, we can plot the stick figure visualizing the result
standingFig = figure();
resultStanding.problem.model.showStick(x);
title('3D Standing'); 
current_t = datetime('now', 'Format', 'yyyyMMdd_HHmmss');
current_t_str = char(current_t);
if useVAE
    filenameFig = ['standing_VAE_' current_t_str '.png'];
else
    filenameFig = ['standing_' current_t_str '.png'];
end

% Create SimResult_Extraction subfolder
if useVAE
    extractFolder = [path2repo, filesep, 'SimResult_Extraction', filesep, resultFolderTag, filesep, char(modeltype)];
else
    extractFolder = [path2repo, filesep, 'SimResult_Extraction', filesep, vaemodel_folder, '_novae'];
end
if ~exist(extractFolder, 'dir')
    mkdir(extractFolder);
end

try
    exportgraphics(standingFig, fullfile(extractFolder, filenameFig));
catch
    saveas(standingFig, fullfile(extractFolder, filenameFig));
end

% If the model is standing on the toes, this is a local optimum. Rerun this
% section and you will find a different solution, due to a different random
% initial guess.

%% Straight running: simulate running with minimal effort while tracking data
% Simulation settings.
N = 50; % number of collocation nodes
sym = 1; % do not simulate symmetric movement
W.effMuscles = 0; % Weight of effort term in objective 1000
W.effMusclesAct = 1e3; % According to Nitschke, 2019
W.effMusclesTor = 1; %1.0e3 / 10;
W.cot = 0; % 5.0e2 / 92 / 74.9646;
W.effTorques = 0;    % Weight of torque term in objective
W.reg        = 0; % Weight of regularization term in objective
W.track      = 0;    % Weight of tracking term in objective
W.dur        = 0;    % No predefined duration
W.speed      = Inf;  % Predefined speed
initialGuess = resultFileStanding;

% Load and resample tracking data 
trackingData = TrackingData.loadStruct(dataFile);
trackingData.preprocessData(N);
% Extract speed and duration (from tracking data, for reference only)
targetspeed_x =  trackingData.variables.mean{strcmp(trackingData.variables.type,'speed') & strcmp(trackingData.variables.name,'x')}; % speed in x direction
targetspeed_z =  trackingData.variables.mean{strcmp(trackingData.variables.type,'speed') & strcmp(trackingData.variables.name,'z')}; % speed in z direction
targetdur =  trackingData.variables.mean{strcmp(trackingData.variables.type,'duration')}; % duration

fprintf('targetspeed_x: %f\n', targetspeed_x);
fprintf('targetspeed_z: %f\n', targetspeed_z);
fprintf('targetdur: %f\n', targetdur);

% Create and automatically initalize an instance of our 2D model class.  
% To fit the tracking data we have to scale the default model. This is done
% using the height and mass of the participant.
model = Gait3d(modelFile);

% Call IntroductionExamples.running3D() to specify the optimizaton problem
% => Take a look inside the function ;)
% speedTag is determined inside running3D based on the manually-set targetspeed
if useVAE
    straightRunningVAE = vaeParams;
    % Call IntroductionExamples.standing3D() to specify the optimizaton problem
    % => Have a look into it ;)
    [problemRunning, speedTag] = running3D(model,trackingData,initialGuess,resultFileRunning,N,sym,W, targetspeed_x, targetspeed_z, targetdur, straightRunningVAE);
else
    [problemRunning, speedTag] = running3D(model,trackingData,initialGuess,resultFileRunning,N,sym,W, targetspeed_x, targetspeed_z, targetdur);
end

%problemRunning.derivativetest
% Create solver and change solver settings
solver = IPOPT();
solver.setOptionField('max_iter', 4500);
solver.setOptionField('tol', 5e-4); % 0.0005
solver.setOptionField('print_level', 3);  % Reduce output (0=none, 3=minimal, 5=verbose)
%solver.setOptionField('dual_inf_tol', 1e-6);
%solver.setOptionField('constr_viol_tol',1e-6);
%solver.setOptionField('acceptable_tol', 1e-6); 

% Solve the optimization problem and save the result. 
resultRunning = solver.solve(problemRunning);
resultRunning.save(resultFileRunning); 

% Save solver status for run_from_config to read
% Result is a class object (not struct), so use isprop/direct access.
% IPOPT stores exit status in resultRunning.info.status (not .problem.nlp.info).
try
    solverStatus = resultRunning.info.status;
catch
    solverStatus = NaN;  % Unknown
end


%% Result extraction
idxStandingJointsAllNodes = problemStanding.idx.states(problemStanding.model.extractState('q'), 1:problemStanding.nNodes);
for nodeIdx = 1:problemStanding.nNodes
    standingJoints(:, nodeIdx) = resultStanding.X(idxStandingJointsAllNodes(:, nodeIdx));
end

idxRunningJointsAllNodes = problemRunning.idx.states(problemRunning.model.extractState('q'), 1:problemRunning.nNodes);
for nodeIdx = 1:problemRunning.nNodes
    runningJoints(:, nodeIdx) = resultRunning.X(idxRunningJointsAllNodes(:, nodeIdx));
end

nDimVaeStr = int2str(nDimVae);
if useVAE
    filenameStanding = ['standingJoints_VAE_' current_t_str '_' nDimVaeStr '.mat'];
    filenameRunning = ['runningJoints_VAE_' current_t_str '_' nDimVaeStr '_' speedTag '.mat'];
    filenameCurvedRunning = ['curvedRunningJoints_VAE_' current_t_str '_' nDimVaeStr '.mat'];
    filenameResult = ['running_VAE_q_qdot_' current_t_str '_' nDimVaeStr '.mat'];
else
    filenameStanding = ['standingJoints_' current_t_str '.mat'];
    filenameRunning = ['runningJoints_' current_t_str '_' speedTag '.mat'];
    filenameCurvedRunning = ['curvedRunningJoints_' current_t_str '.mat'];
    filenameResult = ['running_noVAE_' current_t_str '.mat'];
end

save(fullfile(extractFolder, filenameStanding), 'standingJoints');
save(fullfile(extractFolder, filenameRunning), 'runningJoints');
save(fullfile(extractFolder, filenameResult), 'resultRunning');

%% Plot
figure;
subplot(3,1,1)
plot([runningJoints(7,:) runningJoints(14,:)].*180/pi)
title('Hip Flexion Angle')

subplot(3,1,2)
plot([runningJoints(10,:) runningJoints(17,:)].*180/pi)
title('Knee Flexion Angle')

subplot(3,1,3)
plot([runningJoints(11,:) runningJoints(18,:)].*180/pi)
title('Ankle Flexion Angle')


