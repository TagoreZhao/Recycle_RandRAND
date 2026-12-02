function update=portfolio_penalty_update(rho,details,iteration,elapsed,factor_seconds,cfg)
%PORTFOLIO_PENALTY_UPDATE OSQP section 5.2 normalized residual feedback.
update=struct('iteration',iteration,'rho_before',rho,'rho_proposal',rho,'rho_after',rho, ...
    'normalized_primal',details.normalized_primal,'normalized_dual',details.normalized_dual, ...
    'iteration_seconds_accumulated',elapsed,'factor_seconds',factor_seconds, ...
    'timing_gate',elapsed>=cfg.admm_adaptive_fraction*factor_seconds, ...
    'accepted',false,'reason',"retained");
if details.converged, update.reason="converged"; return; end
if ~cfg.admm_adaptive_rho, update.reason="disabled"; return; end
if iteration>cfg.admm_adapt_until, update.reason="frozen"; return; end
if ~update.timing_gate, update.reason="timing_gate"; return; end
rp=details.normalized_primal; rd=details.normalized_dual;
if rp==0&&rd==0, update.reason="zero_residuals"; return; end
proposal=min(cfg.admm_rho_max,max(cfg.admm_rho_min,rho*sqrt(rp/max(rd,realmin))));
update.rho_proposal=proposal;
if proposal>=rho*cfg.admm_adaptive_tolerance||proposal<=rho/cfg.admm_adaptive_tolerance
    update.rho_after=proposal; update.accepted=true; update.reason="accepted";
else
    update.reason="factor_threshold";
end
end
