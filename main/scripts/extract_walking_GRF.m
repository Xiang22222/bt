%% Extract GRF from walking simulation results
% This script loads the full simulation result objects and extracts GRF
% using model.getGRF(states(:, frame)) for each frame.
%
% Output format per frame (12 values):
%   right Fx, Fy, Fz (in bodyweight)
%   right Mx, My, Mz (in bodyweight*m)
%   left Fx, Fy, Fz (in bodyweight)
%   left Mx, My, Mz (in bodyweight*m)
%
% GRF columns: [R_Fx R_Fy R_Fz R_Mx R_My R_Mz L_Fx L_Fy L_Fz L_Mx L_My L_Mz]

clear; clc;

path2repo = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(path2repo, 'BioMAC-Sim-Toolbox', 'src')));

%% Helper function
function grfAll = extractGRF(resultRunning)
    states = resultRunning.X(resultRunning.problem.idx.states);
    nNodes = size(states, 2);
    grfAll = zeros(12, nNodes);
    for frame = 1:nNodes
        grfAll(:, frame) = resultRunning.problem.model.getGRF(states(:, frame));
    end
end

%% === Walking with VAE ===
resultFile_VAE = fullfile(path2repo, 'SimResult_Extraction', 'model_nll', 'q_qdot_M', 'running_VAE_q_qdot_20260317_222613_81.mat');
fprintf('Loading VAE result: %s\n', resultFile_VAE);
data_VAE = load(resultFile_VAE);
walkingGRF_VAE = extractGRF(data_VAE.resultRunning);
fprintf('VAE GRF extracted: %d x %d\n', size(walkingGRF_VAE));

%% === Walking without VAE ===
resultFile_noVAE = fullfile(path2repo, 'SimResult_Extraction', 'model_epoch100_novae', 'walking_noVAE_speed13.mat');
fprintf('Loading no-VAE result: %s\n', resultFile_noVAE);

if exist(resultFile_noVAE, 'file')
    data_noVAE = load(resultFile_noVAE);
    if isfield(data_noVAE, 'resultRunning')
        resObj = data_noVAE.resultRunning;
    elseif isfield(data_noVAE, 'result')
        resObj = data_noVAE.result;
    else
        error('No recognized result variable in %s', resultFile_noVAE);
    end
    walkingGRF_noVAE = extractGRF(resObj);
    fprintf('No-VAE GRF extracted: %d x %d\n', size(walkingGRF_noVAE));
else
    warning('No-VAE result file not found: %s', resultFile_noVAE);
    walkingGRF_noVAE = [];
end

%% === Save extracted GRF ===
outputFile = fullfile(path2repo, 'evaluation', 'walking_GRF.mat');
save(outputFile, 'walkingGRF_VAE', 'walkingGRF_noVAE');
fprintf('GRF saved to: %s\n', outputFile);
