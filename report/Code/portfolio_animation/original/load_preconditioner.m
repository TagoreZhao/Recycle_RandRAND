%LOAD_PRECONDITIONER Restore saved numerical state without new setup draws.
sketch_metadata=portfolio_load_sketches(fullfile(out,'sketches.mat'),'sketch_id','sketch_key','matrix_id');
assert(sketch_metadata.matrix_id==matrix_id&&isequaln(sketch_metadata.sketch_key,sketch_key), ...
    'portfolio:StaleSketch','Sketch setup changed. Run stage="construct" with rebuild=true.');
sketch_id=sketch_metadata.sketch_id;
construction_key=src.benchmark.construction_key(cfg,method,matrix_id,sketch_id);
construction_file=fullfile(out,'constructions',method+".mat");
assert(isfile(construction_file),'portfolio:MissingConstruction','Construct %s first.',method);
loaded=load(construction_file,'construction'); construction=loaded.construction;
assert(portfolio_construction_key_matches(construction.key,construction_key,cfg), ...
    'portfolio:StaleConstruction','%s setup changed. Reconstruct with rebuild=true.',method);
assert(strlength(construction.error)==0,'portfolio:Construction','%s',construction.error);
saved_sketch=struct;
if construction.group~="control"
    saved_sketch=portfolio_load_sketches(fullfile(out,'sketches.mat'),'groups');
end
[P,Qu,Qv,right_projector,left_projector]=src.benchmark.restore(Aop,G,m,n,cfg,construction,saved_sketch);
Pt=@(z) P(z,'transp');
GP=@(z,d) src.linalg.ls_op(z,d,@(v) G(P(v,'notransp'),'notransp'),@(v) P(G(v,'transp'),'transp'));
restored_forward=P(construction.probes,'notransp'); restored_transpose=P(construction.duals,'transp');
construction.restore_error=max( ...
    norm(restored_forward-construction.probe_action,'fro')/max(norm(construction.probe_action,'fro'),realmin), ...
    norm(restored_transpose-construction.dual_action,'fro')/max(norm(construction.dual_action,'fro'),realmin));
assert(construction.restore_error<1e-10,'portfolio:Restore','Saved action mismatch.');
clear loaded saved_sketch restored_forward restored_transpose sketch_metadata
