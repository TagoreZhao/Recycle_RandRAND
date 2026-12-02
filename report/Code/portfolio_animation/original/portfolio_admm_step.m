function [next,details]=portfolio_admm_step(state,scaled,op,cfg,solution)
%PORTFOLIO_ADMM_STEP OSQP Algorithm 1; preserve the unscaled dual variable.
n=numel(state.v); vtilde=solution(1:n); nu=solution(n+1:end);
ztilde=state.z+(nu-state.dual)./op.Rdiag;
v=cfg.admm_alpha*vtilde+(1-cfg.admm_alpha)*state.v;
relaxed_z=cfg.admm_alpha*ztilde+(1-cfg.admm_alpha)*state.z;
z=min(scaled.upper,max(scaled.lower,relaxed_z+state.dual./op.Rdiag));
dual=state.dual+op.Rdiag.*(relaxed_z-z);
next=state; next.v=v; next.z=z; next.dual=dual;
rp=scaled.C*v-z; rd=scaled.Qdiag.*v+scaled.q+scaled.C'*dual;
primal_scale=max(norm(scaled.C*v,Inf),norm(z,Inf));
dual_scale=max([norm(scaled.Qdiag.*v,Inf),norm(scaled.C'*dual,Inf),norm(scaled.q,Inf)]);
rp_physical=rp./scaled.constraint_scale; rd_physical=rd./scaled.variable_scale/scaled.cost_scale;
ep=cfg.admm_eps_abs+cfg.admm_eps_rel*max(norm((scaled.C*v)./scaled.constraint_scale,Inf),norm(z./scaled.constraint_scale,Inf));
ed=cfg.admm_eps_abs+cfg.admm_eps_rel*max([norm(scaled.Qdiag.*v./scaled.variable_scale,Inf), ...
    norm((scaled.C'*dual)./scaled.variable_scale,Inf),norm(scaled.q./scaled.variable_scale,Inf)])/scaled.cost_scale;
details=struct('vtilde',vtilde,'nu',nu,'primal_residual',norm(rp_physical,Inf), ...
    'dual_residual',norm(rd_physical,Inf),'eps_primal',ep,'eps_dual',ed, ...
    'scaled_primal_residual',norm(rp,Inf),'scaled_dual_residual',norm(rd,Inf), ...
    'normalized_primal',norm(rp,Inf)/max(primal_scale,realmin), ...
    'normalized_dual',norm(rd,Inf)/max(dual_scale,realmin), ...
    'converged',norm(rp_physical,Inf)<=ep&&norm(rd_physical,Inf)<=ed);
end
