function ids=portfolio_select_systems(cfg,trajectory,out)
%PORTFOLIO_SELECT_SYSTEMS Selection never changes the captured trajectory.
if isstring(cfg.benchmark_system_ids), ids=1:trajectory.iteration;
else, ids=cfg.benchmark_system_ids; end
assert(all(ids<=trajectory.iteration),'portfolio:SystemSelection','Requested system IDs have not been captured.');
for id=ids
    file=fullfile(out,'systems',sprintf('system_%06d.mat',id));
    assert(isfile(file),'portfolio:MissingSystem','Missing captured system %d.',id);
end
end
