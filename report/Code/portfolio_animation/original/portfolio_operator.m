function op=portfolio_operator(model,scaled,cfg,rho)
%PORTFOLIO_OPERATOR Actual OSQP KKT and exact Eq. 1.3 LS operator.
p=model.asset_count; k=model.factor_count; n=p+k;
T=ones(n+1,1); T(1:k+1)=cfg.admm_equality_multiplier;
H=scaled.Qdiag+cfg.admm_sigma; L=1./sqrt(H); R=rho*T;
op=struct('key',struct('version',1,'model_id',model.id,'scaling_iterations',cfg.scaling_iterations, ...
    'sigma',cfg.admm_sigma,'equality_multiplier',cfg.admm_equality_multiplier,'rho',rho), ...
    'rho',rho,'mu',1/rho,'Hdiag',H,'Ldiag',L,'Tdiag',T,'Rdiag',R);
op.id=portfolio_hash(op.key);
op.K=[spdiags(H,0,n,n),scaled.C';scaled.C,-spdiags(1./R,0,n+1,n+1)];
op.A=full(spdiags(L,0,n,n)*scaled.C'*spdiags(sqrt(T),0,n+1,n+1));
op.A_size=size(op.A); op.G_size=[2*n+1,n+1];
end
