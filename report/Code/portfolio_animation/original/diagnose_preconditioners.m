%DIAGNOSE_PRECONDITIONERS Measure saved approximations without regression solves.
% Full preconditioned spectra run only when cfg.full_spectra=true.

% Restore one method, estimate its approximation errors, then save immediately.
for method = methods
    diagnostic_file = fullfile(out,'diagnostics',method+".mat");
    % A failed construction is already checkpointed; continue with remaining methods.
    try
        run(fullfile(experiment_here,'load_preconditioner.m'));
    catch construction_error
        if strcmp(construction_error.identifier,'portfolio:Construction')
            fprintf('Skipping failed construction: %s\n',method);
            continue
        end
        rethrow(construction_error);
    end
    diagnostic = construction;
    diagnostic.construction_id = construction.id;
    diagnostic.key = struct('tolerance',cfg.diagnostic_tolerance, ...
        'max_iterations',cfg.diagnostic_max_iterations);
    reuse_diagnostic = false;
    if isfile(diagnostic_file) && ~cfg.rebuild
        old_diagnostic = load(diagnostic_file,'diagnostic');
        old_key = old_diagnostic.diagnostic.key;
        % Legacy diagnostics included this independent, expensive measurement.
        if isfield(old_key,'full_spectra'), old_key = rmfield(old_key,'full_spectra'); end
        if old_diagnostic.diagnostic.construction_id==construction.id && ...
                isequaln(old_key,diagnostic.key)
            fprintf('Reusing diagnostics: %s\n',method);
            reuse_diagnostic = true;
        else
            error('portfolio:StaleDiagnostic','%s diagnostics changed. Use rebuild=true.',method);
        end
    end
    if ~reuse_diagnostic
        try
            % Approximation quality: src norm estimators and explicit definitions.
            tick = tic; rng(cfg.seed+110000); % Fixed independent estimator starts.
            if method~="baseline"
                [Qu,~] = qr(Qu,0);
                [diagnostic.right_projector_error,diagnostic.right_projector_flag] = ...
                    src.metrics.projector_error(right_projector,Qu,n,cfg.diagnostic_tolerance,cfg.diagnostic_max_iterations);
                [diagnostic.right_range_error,diagnostic.right_range_flag] = ...
                    src.metrics.deflation_error(G,Qu,[],m+n,n,cfg.diagnostic_tolerance,cfg.diagnostic_max_iterations);
                if ~isempty(Qv)
                    [Qv,~] = qr(Qv,0);
                    [diagnostic.left_projector_error,diagnostic.left_projector_flag] = ...
                        src.metrics.projector_error(left_projector,Qv,m+n,cfg.diagnostic_tolerance,cfg.diagnostic_max_iterations);
                    [diagnostic.range_error,diagnostic.range_flag] = ...
                        src.metrics.range_error(G,Qv,m+n,n,cfg.diagnostic_tolerance,cfg.diagnostic_max_iterations);
                    [diagnostic.deflation_error,diagnostic.deflation_flag] = ...
                        src.metrics.deflation_error(G,Qu,Qv,m+n,n,cfg.diagnostic_tolerance,cfg.diagnostic_max_iterations);
                    diagnostic.projector_error = max(diagnostic.right_projector_error,diagnostic.left_projector_error);
                    diagnostic.projector_flag = max(diagnostic.right_projector_flag,diagnostic.left_projector_flag);
                    diagnostic.kind = "two-sided deflation; left range; max(left,right) projector";
                else
                    Gtranspose = @(z,d) src.linalg.ls_op(z,d,@(v) G(v,'transp'),@(v) G(v,'notransp'));
                    [diagnostic.range_error,diagnostic.range_flag] = ...
                        src.metrics.range_error(Gtranspose,Qu,n,m+n,cfg.diagnostic_tolerance,cfg.diagnostic_max_iterations);
                    diagnostic.deflation_error = diagnostic.right_range_error;
                    diagnostic.deflation_flag = diagnostic.right_range_flag;
                    diagnostic.projector_error = diagnostic.right_projector_error;
                    diagnostic.projector_flag = diagnostic.right_projector_flag;
                    diagnostic.kind = "right-only deflation/range; right projector (not a normal-approximation bound)";
                end
            end

            % Keep adjoint probes inexpensive; full spectra have a separate checkpoint.
            diagnostic.adjoint_error = src.metrics.adjoint_error(P, ...
                construction.probes(:,1),construction.duals(:,1));
            diagnostic.diagnostic_seconds = toc(tick);
        catch err
            diagnostic.error = string(getReport(err,'extended','hyperlinks','off'));
        end
        % Diagnostic artifacts contain measurements, not copies of large construction factors.
        diagnostic = rmfield(diagnostic,["factor_Q","factor_R","factor_R_U","factor_R_V", ...
            "factor_U_U","factor_U_V","factor_basis","factor_values","probes","duals", ...
            "probe_action","dual_action","config"]);
        src.benchmark.archive(diagnostic_file);
        save(diagnostic_file,'diagnostic','-v7.3');
        fprintf('Diagnosed %-18s: %.2fs\n',method,diagnostic.diagnostic_seconds);
    end
    if cfg.full_spectra
        % Independent checkpoint: adding spectra never rewrites compatible metrics.
        spectrum = portfolio_preconditioned_spectrum(cfg,out,method,construction.id,matrix_id,P,GP,m,n);
        fprintf('Spectrum %-19s: condition %.6g\n',method,spectrum.condition_GP);
    end
    clear P Pt GP construction diagnostic Qu Qv right_projector left_projector
end
