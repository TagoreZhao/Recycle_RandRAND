function registry=portfolio_methods()
%PORTFOLIO_METHODS Exactly the six cases in plotting/convergence_spectrum.
shared=src.benchmark.methods();
ids=["baseline","c_randrand","newton","nystrom","lsrand_explicit","lsrand_basisless"];
[~,indices]=ismember(ids,shared.ids);
registry=struct('ids',ids,'labels',["Unpreconditioned","C-RandRAND","Newton Sketch", ...
    "Nyström","Basic LS RandRAND","Basisless LS RandRAND"], ...
    'families',shared.families(indices),'groups',shared.groups(indices));
end
