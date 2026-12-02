function portfolio_benchmark_operator(root,id,settings,stage)
%PORTFOLIO_BENCHMARK_OPERATOR Adapt existing native setup/diagnostics per operator.
[op,cfg,Aop,G]=portfolio_operator_context(root,id,settings);
out=fullfile(root,'operators',id); matrix_id=id; m=cfg.m; n=cfg.n; %#ok<NASGU>
for group=["constructions","diagnostics","approximation"]
    if ~isfolder(fullfile(out,group)), mkdir(fullfile(out,group)); end
end
sketch_key=portfolio_sketch_key(cfg); methods=cfg.methods; %#ok<NASGU>
experiment_here=fileparts(mfilename('fullpath'));
if stage=="construct"
    registry=src.benchmark.methods(); supported=portfolio_methods();
    for excluded=registry.ids(~ismember(registry.ids,supported.ids))
        src.benchmark.archive(fullfile(out,'constructions',excluded+".mat"));
        src.benchmark.archive(fullfile(out,'diagnostics',excluded+".mat"));
        src.benchmark.archive(fullfile(out,'diagnostics',excluded+"_spectrum.mat"));
    end
    run(fullfile(experiment_here,'construct_preconditioners.m'));
elseif stage=="diagnose"
    portfolio_matrix_properties(op,cfg,out);
    if cfg.full_spectra
        assert(isfile(fullfile(out,'reference','factors.mat')),'portfolio:MissingReference', ...
            'Run reference before complete spectral diagnostics.');
    end
    run(fullfile(experiment_here,'diagnose_preconditioners.m'));
end
end
