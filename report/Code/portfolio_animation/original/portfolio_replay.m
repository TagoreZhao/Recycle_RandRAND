function portfolio_replay(root,id,settings,stage)
%PORTFOLIO_REPLAY Independent RHS references and identical-system LSQR comparison.
saved=load(fullfile(root,'systems',sprintf('system_%06d.mat',id)),'system'); system=saved.system;
[op,cfg,Aop,G]=portfolio_operator_context(root,system.operator_id,settings);
folder=fullfile(root,'replays',sprintf('system_%06d',id));
ref_file=fullfile(folder,'reference.mat');
if stage=="solve"
    assert(isfile(ref_file)&&isfile(fullfile(root,'operators',op.id,'reference','factors.mat')), ...
        'portfolio:MissingReference','Run reference for system %d before solve.',id);
end
shared=portfolio_reference(op,root);
if isfile(ref_file)&&(stage~="reference"||~cfg.rebuild)
    saved=load(ref_file,'reference'); reference=saved.reference;
    assert(reference.operator_id==op.id&&reference.trajectory_id==system.trajectory_id&&reference.shared_id==shared.id, ...
        'portfolio:StaleReference','RHS reference inputs changed.');
else
    tick=tic; xref=shared.R\(shared.Q'*system.g);
    xsvd=shared.factor_V*((shared.factor_U'*system.g)./shared.sigma_G);
    disagreement=norm(xref-xsvd)/max(norm(xref),realmin);
    stationarity=src.metrics.normal_equation_normwise_backward_error(G,system.g,xref,shared.normG2);
    assert(disagreement<1e-6&&stationarity<1e-10,'portfolio:Reference','QR/SVD reference validation failed.');
    nu=sqrt(op.Tdiag).*xref; primal=(system.rhs(1:cfg.m)-constraint_transpose(op,nu))./op.Hdiag;
    recovered=[primal;nu]; saddle_error=norm(op.K*recovered-system.rhs)/max(norm(system.rhs),realmin);
    reference=struct('operator_id',op.id,'trajectory_id',system.trajectory_id,'system_id',id,'shared_id',shared.id, ...
        'xref',xref,'xsvd',xsvd,'qr_svd_relative_difference',disagreement, ...
        'stationarity_backward_error',stationarity,'saddle_relative_residual',saddle_error, ...
        'seconds',toc(tick),'id',portfolio_hash(struct('trajectory',system.trajectory_id,'system',id,'shared',shared.id)));
    if cfg.rebuild, src.benchmark.archive(ref_file); end
    portfolio_save(ref_file,struct('reference',reference));
end
if stage=="reference", return; end
% Existing restore actions are used verbatim. Only the output scope changes.
out=fullfile(root,'operators',op.id); matrix_id=op.id; m=cfg.m; n=cfg.n;
sketch_key=portfolio_sketch_key(cfg); experiment_here=fileparts(mfilename('fullpath'));
metric_fields=["residual_norm","relative_residual_norm","normal_equation_residual_norm", ...
    "relative_normal_equation_residual_norm","relative_residual_gap", ...
    "karlson_walden_backward_error_estimate","linear_system_normwise_backward_error", ...
    "normal_equation_normwise_backward_error","scaled_stationarity_residual", ...
    "relative_forward_error","relative_energy_norm_forward_error"];
solve_key=struct('operator_id',op.id,'reference_id',reference.id);
for name=["max_iterations","metric_frequency","convergence_tolerance","stagnation_tolerance","max_restarts","residual_gap_tolerance"]
    solve_key.(name)=cfg.(name);
end
for method=cfg.methods
    solve_file=fullfile(folder,'solves',method+".mat");
    row=struct('method',method,'system_id',id,'operator_id',op.id,'status',"failed",'error',"", ...
        'iterations',0,'restarts',0,'x',[],'history',table,'flag',NaN,'target_reached',false, ...
        'solve_seconds',NaN,'metric_seconds',NaN,'wall_seconds',NaN, ...
        'saddle_relative_residual',NaN,'reference_id',reference.id,'solve_key',solve_key);
    try
        run(fullfile(experiment_here,'load_preconditioner.m'));
        row.construction_id=construction.id;
        if isfile(solve_file)&&~cfg.rebuild
            old=load(solve_file,'row');
            assert(isequaln(old.row.solve_key,solve_key)&&old.row.construction_id==construction.id, ...
                'portfolio:StaleSolve','Replay inputs changed for system %d / %s.',id,method);
            continue
        end
        probe_before=P(construction.probes,'notransp');
        right=P; if method=="baseline", right=[]; end
        tick=tic;
        [x,flag,~,iterations,~,~,stats]=src.krylov.lsqr_restart(G,system.g, ...
            cfg.convergence_tolerance,cfg.max_iterations,[],right,zeros(n,1), ...
            MetricOperator=G,XRef=reference.xref,V=shared.factor_V,Sigma=shared.sigma_G, ...
            NormG2=shared.normG2,NormGFro=shared.normGFro,MetricFrequency=cfg.metric_frequency, ...
            ConvergenceMetric=cfg.convergence_metric,StagnationMetric=cfg.stagnation_metric, ...
            StagnationTolerance=cfg.stagnation_tolerance,MaxRestarts=cfg.max_restarts);
        row.wall_seconds=toc(tick); row.metric_seconds=stats.metric_seconds;
        row.solve_seconds=max(0,row.wall_seconds-row.metric_seconds);
        row.x=x; row.flag=flag; row.iterations=iterations; row.restarts=numel(stats.restart_iterations); row.stats=stats;
        history=table(stats.iterations,'VariableNames',{'iteration'});
        for name=metric_fields(metric_fields~="relative_residual_gap"), history.(name)=stats.(name); end
        residual_ref=src.metrics.residual_norm(G,system.g,reference.xref);
        history.relative_residual_gap=(history.residual_norm-residual_ref)/residual_ref;
        row.history=history;
        kw=src.metrics.karlson_walden_backward_error_estimate(G,system.g,x,shared.factor_V,shared.sigma_G,shared.normGFro);
        gap=src.metrics.relative_residual_gap(G,system.g,x,reference.xref);
        row.kw_target_reached=isfinite(kw)&&kw<=cfg.convergence_tolerance;
        row.gap_target_reached=isfinite(gap)&&abs(gap)<=cfg.residual_gap_tolerance;
        row.target_reached=row.kw_target_reached&&row.gap_target_reached;
        labels=["converged","iteration_limit","preconditioner_failure","stagnated","breakdown"];
        row.status=labels(flag+1);
        if flag==0&&~row.target_reached, row.status="residual_target_not_met"; end
        row.identical_construction_action=isequal(probe_before,P(construction.probes,'notransp'));
        assert(row.identical_construction_action,'portfolio:Restore','Construction action changed during replay.');
        nu=sqrt(op.Tdiag).*x; primal=(system.rhs(1:m)-constraint_transpose(op,nu))./op.Hdiag;
        row.saddle_relative_residual=norm(op.K*[primal;nu]-system.rhs)/max(norm(system.rhs),realmin);
        if ~isfolder(fullfile(folder,'metrics')), mkdir(fullfile(folder,'metrics')); end
        writetable(history,fullfile(folder,'metrics',method+"_history.csv"));
    catch err
        if startsWith(string(err.identifier),"portfolio:Stale"), rethrow(err); end
        row.error=string(getReport(err,'extended','hyperlinks','off'));
    end
    if cfg.rebuild, src.benchmark.archive(solve_file); end
    portfolio_save(solve_file,struct('row',row,'cfg',cfg));
    fprintf('Replay %d / %s: %d iterations, %s\n',id,method,row.iterations,row.status);
end
end
function value=constraint_transpose(op,nu)
% C'nu = H^(1/2)*A*T^(-1/2)*nu, avoiding a second saved C.
value=(op.A*(nu./sqrt(op.Tdiag)))./op.Ldiag;
end
