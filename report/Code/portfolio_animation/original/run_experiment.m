%RUN_EXPERIMENT OSQP portfolio capture and selected-system LS replay.
experiment_here=fileparts(mfilename('fullpath'));
experiment_root=fileparts(fileparts(fileparts(experiment_here)));
addpath(experiment_root,experiment_here,fullfile(experiment_root,'experiments','data_prep'));
if exist('cfg_overrides','var'), cfg=portfolio_config(cfg_overrides);
else, cfg=portfolio_config(); end
portfolio_run(cfg);
