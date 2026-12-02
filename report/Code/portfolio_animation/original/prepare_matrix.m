%PREPARE_MATRIX Compatibility stage entrypoint for the OSQP sequence runner.
if exist('cfg_overrides','var'), stage_overrides=cfg_overrides;
else, stage_overrides=struct; end
stage_overrides.stage="prepare";
portfolio_run(portfolio_config(stage_overrides));
