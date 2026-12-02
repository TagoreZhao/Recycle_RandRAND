function trajectory=portfolio_capture(model,cfg,out)
%PORTFOLIO_CAPTURE Accurate OSQP trajectory, immutable systems, resumable state.
key=struct('version',1,'model_id',model.id);
names=["admm_eps_abs","admm_eps_rel","admm_sigma","admm_alpha","admm_rho_initial", ...
    "admm_equality_multiplier","admm_adaptive_rho","admm_adapt_until","admm_rho_min", ...
    "admm_rho_max","admm_adaptive_tolerance","admm_adaptive_fraction","scaling_iterations"];
for name=names, key.(name)=cfg.(name); end
here=fileparts(mfilename('fullpath'));
for name=["portfolio_capture","portfolio_admm_step","portfolio_equilibrate","portfolio_operator","portfolio_penalty_update"]
    key.implementation.(name)=portfolio_file_hash(fullfile(here,name+".m"));
end
file=fullfile(out,'trajectory','checkpoint.mat');
if cfg.rebuild
    for group=["trajectory","systems","operators","replays","report"]
        folder=fullfile(out,group);
        if isfolder(folder)
            destination=fullfile(out,'superseded'); if ~isfolder(destination), mkdir(destination); end
            [~,stamp]=fileparts(tempname); movefile(folder,fullfile(destination,group+"_"+stamp));
        end
    end
end
for group=["trajectory","systems","operators","replays","report"]
    if ~isfolder(fullfile(out,group)), mkdir(fullfile(out,group)); end
end
if isfile(file)
    saved=load(file,'trajectory'); trajectory=saved.trajectory;
    assert(isequaln(trajectory.key,key),'portfolio:StaleTrajectory','ADMM inputs changed. Rebuild admm explicitly.');
else
    scaled=portfolio_equilibrate(model,cfg.scaling_iterations);
    w=ones(model.asset_count,1)/model.asset_count; v=[w;model.F'*w]./scaled.variable_scale;
    state=struct('v',v,'z',scaled.C*v,'dual',zeros(size(scaled.C,1),1),'rho',cfg.admm_rho_initial);
    trajectory=struct('key',key,'id',portfolio_hash(key),'scaled',scaled,'state',state, ...
        'iteration',0,'status',"running",'history',table,'updates',table, ...
        'operator_ids',strings(0,1),'operator_rhos',zeros(0,1),'accumulated_seconds',0, ...
        'factor_seconds',0,'factorization_seconds_total',0,'solve_seconds_total',0);
    portfolio_save(file,struct('trajectory',trajectory));
end
scaled=trajectory.scaled; permutation=symamd([spdiags(scaled.Qdiag+cfg.admm_sigma,0,numel(scaled.q),numel(scaled.q)), ...
    scaled.C';scaled.C,speye(size(scaled.C,1))]);
loaded_id=""; factors=struct;
% A completed system is the commit record: recover an interrupted checkpoint write.
while isfile(fullfile(out,'systems',sprintf('system_%06d.mat',trajectory.iteration+1)))
    saved=load(fullfile(out,'systems',sprintf('system_%06d.mat',trajectory.iteration+1)),'system'); s=saved.system;
    assert(s.trajectory_id==trajectory.id,'portfolio:StaleSystem','System belongs to another trajectory.');
    if s.status~="completed", break; end
    trajectory=commit(trajectory,s); portfolio_save(file,struct('trajectory',trajectory));
end
if trajectory.status=="converged"||trajectory.iteration>=cfg.admm_max_iterations
    export_indexes(trajectory,out); return
end
trajectory.status="running";
for iteration=trajectory.iteration+1:cfg.admm_max_iterations
    state=trajectory.state; op=portfolio_operator(model,scaled,cfg,state.rho);
    folder=fullfile(out,'operators',op.id); spec=fullfile(folder,'specification.mat');
    if ~isfile(spec), portfolio_save(spec,struct('operator',op)); end
    factors_file=fullfile(folder,'driver_factors.mat');
    setup=0;
    if loaded_id~=op.id
        if isfile(factors_file)
            saved=load(factors_file,'factors'); factors=saved.factors;
        else
            tick=tic; [Lf,Df,pf]=ldl(op.K(permutation,permutation),'vector');
            factors=struct('L',Lf,'D',Df,'permutation',permutation(pf),'seconds',toc(tick),'operator_id',op.id);
            setup=factors.seconds; portfolio_save(factors_file,struct('factors',factors));
        end
        assert(factors.operator_id==op.id,'portfolio:StaleFactor','Direct factor identity mismatch.');
        loaded_id=op.id; trajectory.factor_seconds=factors.seconds;
    end
    f=cfg.admm_sigma*state.v-scaled.q; c=state.z-state.dual./op.Rdiag;
    rhs=[f;c]; g=[op.Ldiag.*f;-sqrt(op.rho)*sqrt(op.Tdiag).*c];
    system=struct('version',1,'id',iteration,'trajectory_id',trajectory.id,'model_id',model.id, ...
        'operator_id',op.id,'rho',op.rho,'mu',op.mu,'status',"pending", ...
        'rhs',rhs,'g',g,'state_before',state,'factorization_seconds',setup);
    system_file=fullfile(out,'systems',sprintf('system_%06d.mat',iteration));
    portfolio_save(system_file,struct('system',system));
    tick=tic;
    solution=zeros(size(rhs)); perm=factors.permutation;
    solution(perm)=factors.L'\(factors.D\(factors.L\rhs(perm)));
    [next,details]=portfolio_admm_step(state,scaled,op,cfg,solution);
    residual=norm(op.K*solution-rhs,Inf)/(norm(op.K,Inf)*norm(solution,Inf)+norm(rhs,Inf));
    assert(all(isfinite(solution))&&isfinite(residual)&&residual<1e-10, ...
        'portfolio:DirectSolve','Direct saddle solve failed backward-error validation.');
    seconds=toc(tick); accumulated=trajectory.accumulated_seconds+seconds;
    update=portfolio_penalty_update(state.rho,details,iteration,accumulated,trajectory.factor_seconds,cfg);
    next.rho=update.rho_after;
    vphysical=scaled.variable_scale.*next.v; w=vphysical(1:model.asset_count);
    variance=norm(model.F'*w)^2+sum(model.asset_variance.*w.^2);
    row=struct('iteration',iteration,'operator_id',op.id,'rho',op.rho, ...
        'primal_residual',details.primal_residual,'dual_residual',details.dual_residual, ...
        'eps_primal',details.eps_primal,'eps_dual',details.eps_dual, ...
        'scaled_primal_residual',details.scaled_primal_residual,'scaled_dual_residual',details.scaled_dual_residual, ...
        'objective',variance-model.means'*w/model.gamma,'expected_return',model.means'*w, ...
        'variance',variance,'volatility',sqrt(variance),'budget_error',abs(sum(w)-1), ...
        'minimum_weight',min(w),'maximum_weight',max(w),'concentration',sum(w.^2), ...
        'negative_weight_violation',max(0,-min(w)),'factor_equality_error',norm(vphysical(model.asset_count+1:end)-model.F'*w,Inf), ...
        'direct_backward_error',residual,'solve_seconds',seconds,'factorization_seconds',setup);
    system.status="completed"; system.solution=solution; system.state_after=next;
    system.details=details; system.update=update; system.row=row;
    system.solve_seconds=seconds; system.accumulated_seconds=accumulated; system.factor_seconds=trajectory.factor_seconds;
    portfolio_save(system_file,struct('system',system));
    trajectory=commit(trajectory,system); portfolio_save(file,struct('trajectory',trajectory));
    if iteration==1||mod(iteration,25)==0||update.accepted||details.converged
        fprintf('ADMM %d: rho %.5g, primal %.3g, dual %.3g, %s\n',iteration,op.rho, ...
            details.primal_residual,details.dual_residual,update.reason);
        export_indexes(trajectory,out);
    end
    if details.converged, break; end
end
if trajectory.status~="converged", trajectory.status="iteration_limit"; end
portfolio_save(file,struct('trajectory',trajectory)); export_indexes(trajectory,out);
end
function t=commit(t,s)
assert(s.id==t.iteration+1,'portfolio:Sequence','Nonconsecutive completed system.');
t.iteration=s.id; t.state=s.state_after; t.history=[t.history;struct2table(s.row)];
t.updates=[t.updates;struct2table(s.update)];
if ~ismember(s.operator_id,t.operator_ids)
    t.operator_ids(end+1,1)=s.operator_id; t.operator_rhos(end+1,1)=s.rho;
end
t.accumulated_seconds=s.accumulated_seconds;
if s.update.accepted, t.accumulated_seconds=0; end
t.factor_seconds=s.factor_seconds;
t.factorization_seconds_total=t.factorization_seconds_total+s.factorization_seconds;
t.solve_seconds_total=t.solve_seconds_total+s.solve_seconds;
if s.details.converged, t.status="converged"; else, t.status="running"; end
end
function export_indexes(t,out)
writetable(t.history,fullfile(out,'trajectory','history.csv'));
writetable(t.updates,fullfile(out,'trajectory','penalty_updates.csv'));
manifest=t.history(:,{'iteration','operator_id','rho'}); manifest.Properties.VariableNames{1}='system_id';
manifest.status=repmat("completed",height(manifest),1);
writetable(manifest,fullfile(out,'systems','manifest.csv'));
end
