function portfolio_run(cfg)
%PORTFOLIO_RUN Stages separate model/capture/shared setup from selected RHS replay.
out=char(cfg.output_folder); if ~isfolder(out), mkdir(out); end
saved_rng=rng; cleanup_rng=onCleanup(@() rng(saved_rng));
threads=maxNumCompThreads(cfg.threads); cleanup_threads=onCleanup(@() maxNumCompThreads(threads));
for stage=cfg.stage
    file=fullfile(out,'model.mat');
    if stage=="prepare"||(stage=="admm"&&~isfile(file))
        model=portfolio_prepare_model(cfg,out);
    else
        assert(isfile(file),'portfolio:MissingModel','Run prepare before %s.',stage);
        saved=load(file,'model'); model=saved.model;
        [~,~,key]=portfolio_input(cfg);
        assert(isequaln(model.key,key),'portfolio:StaleModel','Model inputs changed; rebuild prepare explicitly.');
    end
    if stage=="prepare", continue; end
    if stage=="admm", portfolio_capture(model,cfg,out); continue; end
    checkpoint=fullfile(out,'trajectory','checkpoint.mat');
    assert(isfile(checkpoint),'portfolio:MissingTrajectory','Run admm first.');
    saved=load(checkpoint,'trajectory'); trajectory=saved.trajectory;
    assert(trajectory.key.model_id==model.id,'portfolio:StaleTrajectory','Model changed; rebuild admm.');
    for name=string(fieldnames(trajectory.key))'
        if isfield(cfg,name)
            assert(isequaln(trajectory.key.(name),cfg.(name)),'portfolio:StaleTrajectory', ...
                'Captured ADMM setting %s changed; use matching settings or rebuild admm.',name);
        end
    end
    ids=portfolio_select_systems(cfg,trajectory,out);
    if stage=="report", portfolio_report(model,trajectory,cfg,out,ids); continue; end
    if ismember(stage,["construct","diagnose"])
        % Operator analyses are complete even when only a few RHS are replayed.
        for operator_id=reshape(trajectory.operator_ids,1,[])
            portfolio_benchmark_operator(out,operator_id,cfg,stage);
        end
    else
        if stage=="reference"
            for operator_id=reshape(trajectory.operator_ids,1,[])
                op=portfolio_operator_context(out,operator_id,cfg);
                portfolio_reference(op,out);
            end
        end
        for id=ids, portfolio_replay(out,id,cfg,stage); end
    end
end
fprintf('OSQP portfolio output: %s\n',out);
end
