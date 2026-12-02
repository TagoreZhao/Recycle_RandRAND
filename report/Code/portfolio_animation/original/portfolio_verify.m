function result=portfolio_verify(model,t,cfg,out,ids)
%PORTFOLIO_VERIFY Independent capture/identity/selection consistency audit.
checks=struct('input_dimensions',model.dimensions.G(2)==model.asset_count+model.factor_count+1, ...
    'risk_diagonal',model.covariance_diagonal_relative_error<1e-10, ...
    'chronology',all(diff(model.source_ids)>0),'contiguous_system_ids',true, ...
    'direct_solves',true,'ls_right_hand_sides',true,'operator_definitions',true, ...
    'penalty_decisions',true,'selected_references',true,'selected_replays',true);
loaded_id=""; op=struct;
for id=1:t.iteration
    file=fullfile(out,'systems',sprintf('system_%06d.mat',id)); saved=load(file,'system'); s=saved.system;
    checks.contiguous_system_ids=checks.contiguous_system_ids&&s.id==id&&s.trajectory_id==t.id&&s.status=="completed";
    if loaded_id~=s.operator_id
        [op,~]=portfolio_operator_context(out,s.operator_id,cfg); loaded_id=s.operator_id;
        expected_op=portfolio_operator(model,t.scaled,cfg,s.rho);
        checks.operator_definitions=checks.operator_definitions&&isequaln(op.key,expected_op.key)&& ...
            isequal(op.A,expected_op.A)&&isequal(op.K,expected_op.K);
    end
    residual=norm(op.K*s.solution-s.rhs,Inf)/(norm(op.K,Inf)*norm(s.solution,Inf)+norm(s.rhs,Inf));
    checks.direct_solves=checks.direct_solves&&isfinite(residual)&&residual<1e-10;
    m=op.A_size(1); expected_g=[op.Ldiag.*s.rhs(1:m);-sqrt(op.rho)*sqrt(op.Tdiag).*s.rhs(m+1:end)];
    checks.ls_right_hand_sides=checks.ls_right_hand_sides&&isequal(s.g,expected_g);
    expected=portfolio_penalty_update(s.rho,s.details,id,s.accumulated_seconds,s.factor_seconds,cfg);
    checks.penalty_decisions=checks.penalty_decisions&&isequaln(s.update,expected);
end
for id=ids
    path=fullfile(out,'replays',sprintf('system_%06d',id));
    checks.selected_references=checks.selected_references&&isfile(fullfile(path,'reference.mat'));
    for method=cfg.methods
        file=fullfile(path,'solves',method+".mat");
        if ~isfile(file), checks.selected_replays=false;
        else
            saved=load(file,'row'); checks.selected_replays=checks.selected_replays&&saved.row.status~="failed";
        end
    end
end
plot_files=["matrix/singular_spectrum","matrix/normal_spectrum","matrix/geometry", ...
    "matrix/deflation_reference","matrix/ridge_filter","approximation/deflation_error", ...
    "approximation/projector_error","approximation/range_error","approximation/preconditioned_spectra"];
plot_pairs=0;
for operator_id=reshape(t.operator_ids,1,[])
    for file=plot_files
        base=fullfile(out,'operators',operator_id,file);
        plot_pairs=plot_pairs+(isfile(base+".png")&&isfile(base+".pdf"));
    end
end
replay_plot_pairs=0; expected_replay_plot_pairs=0; replay_plot_assignment=true;
for id=1:t.iteration
    folder=fullfile(out,'replays',sprintf('system_%06d',id));
    if ~isfolder(folder), continue; end
    expected_replay_plot_pairs=expected_replay_plot_pairs+numel(plot_files);
    for file=plot_files
        base=fullfile(folder,file); replay_plot_pairs=replay_plot_pairs+(isfile(base+".png")&&isfile(base+".pdf"));
    end
    manifest_file=fullfile(folder,'plot_manifest.json');
    if isfile(manifest_file)
        manifest=jsondecode(fileread(manifest_file));
        replay_plot_assignment=replay_plot_assignment&&manifest.system_id==id&&string(manifest.operator_id)==t.history.operator_id(id);
    else, replay_plot_assignment=false; end
end
result=struct('checks',checks,'operator_plot_pairs',plot_pairs, ...
    'complete_operator_plots',plot_pairs==9*numel(t.operator_ids), ...
    'replay_plot_pairs',replay_plot_pairs,'complete_replay_operator_plots',replay_plot_pairs==expected_replay_plot_pairs, ...
    'replay_plot_assignment_consistent',replay_plot_assignment, ...
    'capture_consistent',checks.input_dimensions&&checks.risk_diagonal&&checks.chronology&& ...
    checks.contiguous_system_ids&&checks.direct_solves&&checks.penalty_decisions&& ...
    checks.ls_right_hand_sides&&checks.operator_definitions, ...
    'complete_selected_replay',checks.selected_references&&checks.selected_replays, ...
    'trajectory_status',t.status,'captured_systems',t.iteration,'distinct_operators',numel(t.operator_ids), ...
    'selected_system_ids',ids,'source_hashes',model.key.input_hashes,'implementation_hashes',t.key.implementation);
end
