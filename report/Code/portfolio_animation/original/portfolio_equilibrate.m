function scaled=portfolio_equilibrate(model,iterations)
%PORTFOLIO_EQUILIBRATE Fixed modified Ruiz scaling, OSQP Algorithm 2.
Q=model.Qdiag; q=model.q; C=model.C; lower=model.lower; upper=model.upper;
dv=ones(numel(q),1); de=ones(size(C,1),1); cost=1;
for i=1:iterations
    vnorm=max(abs(Q),full(max(abs(C),[],1))'); enorm=full(max(abs(C),[],2));
    vnorm(vnorm<1e-4)=1; enorm(enorm<1e-4)=1;
    vnorm=min(vnorm,1e4); enorm=min(enorm,1e4);
    vstep=1./sqrt(vnorm); estep=1./sqrt(enorm);
    Q=vstep.^2.*Q; q=vstep.*q;
    C=spdiags(estep,0,numel(estep),numel(estep))*C*spdiags(vstep,0,numel(q),numel(q));
    lower=estep.*lower; upper=estep.*upper;
    normalization=max(mean(abs(Q)),norm(q,Inf));
    if normalization==0, normalization=1; end
    cstep=1/normalization; Q=cstep*Q; q=cstep*q;
    dv=dv.*vstep; de=de.*estep; cost=cost*cstep;
end
scaled=struct('Qdiag',Q,'q',q,'C',C,'lower',lower,'upper',upper, ...
    'variable_scale',dv,'constraint_scale',de,'cost_scale',cost,'iterations',iterations);
end
