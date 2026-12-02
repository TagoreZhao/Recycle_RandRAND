%CONSTRUCT_PRECONDITIONERS Shared two-group comparison; no diagnostics or solves.
sketch_file=fullfile(out,'sketches.mat'); reuse_sketches=false;
if isfile(sketch_file)
    sketches=portfolio_load_sketches(sketch_file);
    reuse_sketches=isequaln(sketches.sketch_key,sketch_key)&&sketches.matrix_id==matrix_id;
    assert(reuse_sketches||cfg.rebuild,'portfolio:StaleSketch', ...
        'Sketch setup changed. Run stage="construct" with rebuild=true; previous artifacts are preserved.');
end
if ~reuse_sketches
    sketches=portfolio_build_sketches(Aop,m,n,cfg);
    sketches.sketch_key=sketch_key; sketches.sketch_id=string(tempname); sketches.matrix_id=matrix_id;
    src.benchmark.archive(sketch_file);
    save(sketch_file,'-struct','sketches','-v7.3');
    for inventory=["sketch_inventory","derived_inventory","random_inventory","shared_construction_cost"]
        writetable(sketches.(inventory),fullfile(out,inventory+".csv"));
    end
end
sketch_id=sketches.sketch_id;
for method=methods
    construction_key=src.benchmark.construction_key(cfg,method,matrix_id,sketch_id);
    construction_file=fullfile(out,'constructions',method+".mat");
    if isfile(construction_file)&&~cfg.rebuild
        old=load(construction_file,'construction');
        assert(portfolio_construction_key_matches(old.construction.key,construction_key,cfg), ...
            'portfolio:StaleConstruction','%s setup changed. Reconstruct with rebuild=true.',method);
        fprintf('Reusing %s\n',method); continue
    end
    construction=src.benchmark.construct(Aop,m,n,cfg,method,sketches);
    construction.key=construction_key; construction.id=string(tempname); construction.config=cfg;
    src.benchmark.archive(construction_file);
    save(construction_file,'construction','-v7.3');
    fprintf('Constructed %s: %.2fs\n',method,construction.setup_seconds);
    if strlength(construction.error)>0, fprintf('%s\n',construction.error);
    else, run(fullfile(experiment_here,'load_preconditioner.m')); end
    clear P Pt GP construction Qu Qv right_projector left_projector
end
clear sketches
