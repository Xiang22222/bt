%% Extract GRF from running simulation results
% Output: evaluation/running_GRF.mat with runningGRF_VAE (12 x nNodes)
% and runningGRF_noVAE if available
%
% GRF rows: [R_Fx R_Fy R_Fz R_Mx R_My R_Mz L_Fx L_Fy L_Fz L_Mx L_My L_Mz]

clear; clc;

path2repo = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(path2repo, '..', 'BioMAC-Sim-Toolbox', 'src')));

%% Helper function
function grfAll = extractGRF(resultRunning)
    states = resultRunning.X(resultRunning.problem.idx.states);
    nNodes = size(states, 2);
    grfAll = zeros(12, nNodes);
    for frame = 1:nNodes
        grfAll(:, frame) = resultRunning.problem.model.getGRF(states(:, frame));
    end
end

%% === Running with VAE ===
resultFile_VAE = fullfile(path2repo, 'SimResult_Extraction', 'model_nll', 'q_qdot_M', 'running_VAE_q_qdot_20260329_190433_81.mat');
fprintf('Loading Running VAE result: %s\n', resultFile_VAE);
data_VAE = load(resultFile_VAE);
runningGRF_VAE = extractGRF(data_VAE.resultRunning);
fprintf('Running VAE GRF extracted: %d x %d\n', size(runningGRF_VAE));

%% === Running without VAE ===
% Full no-VAE running resultRunning object (from 2.7 m/s no-VAE run on 2026-04-22).
resultFile_noVAE = fullfile(path2repo, 'SimResult_Extraction', ...
    'model_epoch100_novae', 'running_noVAE_speed27.mat');
fprintf('Loading Running noVAE result: %s\n', resultFile_noVAE);

if exist(resultFile_noVAE, 'file')
    data_noVAE = load(resultFile_noVAE);
    % OCPresults files save via resultRunning.save(), which stores the object
    % under the variable name 'result'. SimResult_Extraction files (saved via
    % `save(..., 'resultRunning')`) store it under 'resultRunning'. Handle both.
    if isfield(data_noVAE, 'resultRunning')
        resObj = data_noVAE.resultRunning;
    elseif isfield(data_noVAE, 'result')
        resObj = data_noVAE.result;
    else
        error('No recognized result variable in %s', resultFile_noVAE);
    end
    runningGRF_noVAE = extractGRF(resObj);
    fprintf('Running noVAE GRF extracted: %d x %d\n', size(runningGRF_noVAE));
else
    warning('No-VAE running result file not found: %s', resultFile_noVAE);
    runningGRF_noVAE = [];
end

%% === Save extracted GRF ===
outputFile = fullfile(path2repo, 'evaluation', 'running_GRF.mat');
save(outputFile, 'runningGRF_VAE', 'runningGRF_noVAE');
fprintf('Running GRF saved to: %s\n', outputFile);
