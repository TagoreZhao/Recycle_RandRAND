function Astat = solve_deflate_M_P_surface(cfg, params, save_dir)
%SOLVE_DEFLATE_M_P_SURFACE  Run M*P deflation-preconditioned PCG on a 3D surface mesh.
%   ASTAT = SOLVE_DEFLATE_M_P_SURFACE(CFG, PARAMS, SAVE_DIR)
%
%   Adapted from src.solver.solve_deflate_M_P for surface meshes embedded
%   in R^3 (e.g., unit sphere).  Key differences:
%     - KL noise uses 3D cosine modes (eval_cosine_modes_3d)
%     - Kappa functions take (x, y, z, t) instead of (x, y, t)
%     - Kappa animation renders 3D surface with color-mapped diffusivity
%
%   Inputs:
%     cfg      - struct with fields: mesh, cn, kappaFun, name, kappa_label,
%                cx, cy, cz, sx, sy, sz, sr, fN, neu_mask
%     params   - struct with solver hyperparameters
%     save_dir - directory to save per-run results
%
%   Output:
%     Astat - struct with iteration counts, residuals, flags, diffs

    import src.precond.*

    if ~exist(save_dir, 'dir')
        mkdir(save_dir);
    end

    % --- Unpack config ---
    msh      = cfg.mesh;
    cn       = cfg.cn;
    kappaFun = cfg.kappaFun;

    % --- Unpack params ---
    sm_eig             = params.sm_eig;
    lg_eig             = params.lg_eig;
    tau                = params.tau;
    q                  = params.q;
    SOLVER_TOL         = params.SOLVER_TOL;
    SOLVER_MAXIT       = params.SOLVER_MAXIT;
    ICHOL_PREC_REFRESH = params.ICHOL_PREC_REFRESH;
    DEFLAT_PREC_REFRESH = params.DEFLAT_PREC_REFRESH;
    DINVERSE_PREC_REFRESH = params.DINVERSE_PREC_REFRESH;
    dt                 = params.dt;
    Tstep              = params.Tstep;
    sigma              = params.sigma;
    Kmodes             = params.Kmodes;
    snapshot_steps     = params.snapshot_steps;
    num_eigs           = params.num_eigs;

    % --- Variant lists (code + display name).  Two buckets:
    %     * standalone: ICHOL + deflation
    %     * amg:        ICHOL + AMG-deflation
    %   Codes: 0 = exact eigs, 1 = Gaussian + power iter, 2 = SJLT,
    %          3 = sketched tentative prolongator + Chebyshev high-pass.
    standalone_variants = params.standalone_variants;   % struct array: .code, .name
    amg_variants        = params.amg_variants;          % struct array: .code, .name

    % --- Tentative + Chebyshev params (only standalone code 3 uses these) ---
    tent_theta            = params.tent_theta;
    cheb_degree           = params.cheb_degree;
    drop_rel_tol          = params.drop_rel_tol;

    if isfield(params, 'visualize_kappa')
        visualize_kappa = params.visualize_kappa;
    else
        visualize_kappa = false;
    end

    if isfield(params, 'visualize_eigs')
        visualize_eigs = params.visualize_eigs;
    else
        visualize_eigs = false;
    end

    if isfield(params, 'AMG_PREC_REFRESH')
        AMG_PREC_REFRESH = params.AMG_PREC_REFRESH;
    else
        AMG_PREC_REFRESH = 1;
    end

    if isfield(params, 'skip_unprecond')
        skip_unprecond = params.skip_unprecond;
    else
        skip_unprecond = false;
    end

    % --- AMG hyperparameters (forwarded to make_amg_preconditioner) ---
    if isfield(params, 'amg')
        amg_opts = params.amg;
    else
        amg_opts = struct();
    end
    if ~isfield(amg_opts, 'maxLevels'),     amg_opts.maxLevels     = 3;     end
    if ~isfield(amg_opts, 'minCoarseSize'), amg_opts.minCoarseSize = 800;   end
    if ~isfield(amg_opts, 'theta'),         amg_opts.theta         = 0.05;  end
    if ~isfield(amg_opts, 'omegaInterp'),   amg_opts.omegaInterp   = 4/3;   end
    if ~isfield(amg_opts, 'omegaSmooth'),   amg_opts.omegaSmooth   = 2/3;   end
    if ~isfield(amg_opts, 'preSmooth'),     amg_opts.preSmooth     = 1;     end
    if ~isfield(amg_opts, 'postSmooth'),    amg_opts.postSmooth    = 1;     end
    if ~isfield(amg_opts, 'maxAggSize'),    amg_opts.maxAggSize    = 16;    end
    if ~isfield(amg_opts, 'coarseSolve'),   amg_opts.coarseSolve   = 'chol';end

    % For K(t)
    eigK_large  = cell(numel(snapshot_steps),1);
    eigK_small  = cell(numel(snapshot_steps),1);

    % For A(t) = D_II + dt*K_II(t)
    eigA_large  = cell(numel(snapshot_steps),1);
    eigA_small  = cell(numel(snapshot_steps),1);

    snap_ptr       = 0;
    snapshot_times = [];

    num_standalone = numel(standalone_variants);
    num_amg        = numel(amg_variants);

    % --- Mesh quantities ---
    N      = msh.N;
    IN     = msh.IN;
    Bdry   = msh.Bdry;
    numIN  = msh.numIN;
    numBdry = msh.numB;

    % --- Initial condition ---
    c = zeros(N, Tstep);
    c(Bdry, 1) = cn(Bdry);

    % Precompute Dirichlet coupling
    Dc0    = msh.D * cn;
    Dc0_IN = Dc0(IN);

    % Precompute Neumann load on interior DOFs (constant across timesteps)
    fN_I = cfg.fN(IN);

    % --- KL noise basis (3D cosine modes) ---
    kvec     = generate_kvec_3d(Kmodes);
    bbox     = [cfg.cx - cfg.sx, cfg.cx + cfg.sx, ...
                cfg.cy - cfg.sy, cfg.cy + cfg.sy, ...
                cfg.cz - cfg.sz, cfg.cz + cfg.sz];
    Phi      = eval_cosine_modes_3d(msh.p, kvec, bbox);   % N x Kmodes
    Phi_IN   = Phi(IN, :);                                  % numIN x Kmodes
    Phi_Bdry = Phi(Bdry, :);                                % numB x Kmodes
    dBeta    = sqrt(dt) * randn(Kmodes, Tstep);             % pre-generate all increments

    % --- Statistics ---
    Astat.unprecond_solver_its = zeros(Tstep-1, 1);
    Astat.chol_solver_its = zeros(Tstep-1, 1);
    Astat.ichol_solver_its = zeros(Tstep-1, 1);
    Astat.amg_precond_solver_its = zeros(Tstep-1, 1);
    for vi = 1:num_standalone
        Astat.([standalone_variants(vi).name '_solver_its']) = zeros(Tstep-1, 1);
    end
    for vi = 1:num_amg
        Astat.([amg_variants(vi).name '_solver_its']) = zeros(Tstep-1, 1);
    end
    Astat.relres     = zeros(Tstep-1, 1);
    Astat.flags      = zeros(Tstep-1, 1);
    Astat.ReldiffF      = NaN(Tstep-1, 1);
    Astat.InvRelDiff = NaN(Tstep-1, 1);
    Astat.LowRankInvRelDiff = NaN(Tstep-1, 1);
    Astat.RelInitdiffF = NaN(Tstep-1, 1);

    % --- Per-variant subspace storage ---
    V_all     = cell(1, num_standalone);
    V_all_amg = cell(1, num_amg);   % deflation V built with AMG-approximated A^{-1}

    % --- Locate exact-eigenvector variant for low-rank metric (in standalone bucket) ---
    standalone_codes = [standalone_variants.code];
    exact_vi = find(standalone_codes == 0, 1);
    if isempty(exact_vi)
        exact_vi = 1;  % fallback to first variant
    end

    %% ---------------------------- Time stepping -------------------------------
    for n = 1:Tstep-1
        tcur = n * dt;
        fprintf('[%s] t = %.3f\n', cfg.name, tcur);

        % --- ADDITIVE KL noise (mass-weighted Galerkin projection) ---
        dw_nodes_IN   = Phi_IN * dBeta(:, n);           % numIN x 1
        dw_nodes_Bdry = Phi_Bdry * dBeta(:, n);         % numB x 1
        if numBdry > 0
            noiseI = sigma * (msh.D_II * dw_nodes_IN + msh.D_IB * dw_nodes_Bdry);
        else
            noiseI = sigma * (msh.D_II * dw_nodes_IN);
        end

        % --- external forcing (zero) ---
        fI = zeros(numIN, 1);

        % --- assemble K_II(t_n) and K_IB(t_n) using 3D centroids ---
        kappa_e = kappaFun(msh.cent(:,1), msh.cent(:,2), msh.cent(:,3), tcur);
        Vscale  = msh.Vunit .* repelem(kappa_e, 9);
        Vii     = Vscale(msh.idxII);
        K_II = sparse(msh.I_II, msh.J_II, Vii, numIN, numIN);
        if numBdry > 0
            Vib  = Vscale(msh.idxIB);
            K_IB = sparse(msh.I_IB, msh.J_IB, Vib, numIN, numBdry);
        else
            K_IB = sparse(numIN, 0);
        end

        % --- system and RHS on interior DOFs ---
        A_II = msh.D_II + dt * K_II;
        if numBdry > 0
            rhsI = fI + msh.D_II * c(IN,n) + noiseI - (Dc0_IN + dt*(K_IB * cn(Bdry))) + dt * fN_I;
        else
            rhsI = fI + msh.D_II * c(IN,n) + noiseI + dt * fN_I;
        end

        %% -------- Ichol Preconditioner -----
        if (mod(n-1, ICHOL_PREC_REFRESH) == 0)
            fprintf('build new ichol preconditioner\n');
            L = ichol(A_II, struct('type','nofill'));
            Lt = L';
        end

        if mod(n-1, AMG_PREC_REFRESH) == 0
            fprintf('build new AMG preconditioner (ICHOL smoother)\n');
            Mapply = make_amg_preconditioner(A_II, ...
                'maxLevels',     amg_opts.maxLevels, ...
                'minCoarseSize', amg_opts.minCoarseSize, ...
                'theta',         amg_opts.theta, ...
                'omegaInterp',   amg_opts.omegaInterp, ...
                'preSmooth',     amg_opts.preSmooth, ...
                'postSmooth',    amg_opts.postSmooth, ...
                'maxAggSize',    amg_opts.maxAggSize, ...
                'coarseSolve',   amg_opts.coarseSolve, ...
                'fineSmootherL',  L, ...
                'fineSmootherLt', Lt);
        end

        if (mod(n-1, DINVERSE_PREC_REFRESH) == 0)
            fprintf('build exact Chol preconditioner\n');
            [R,flag_chol,P] = chol(A_II,'lower');
            invApply =  @(x) ( ( ( P * ( ( ( R \ ( ((x)' * P)' ) )' / R )' ) ) )' )';
            if flag_chol ~= 0
                warning('Cholesky failed at time step %d (flag = %d).', n, flag_chol);
            end
        end

        %% ---------- Deflation Preconditioner (per-variant) -------------
        if (mod(n-1, DEFLAT_PREC_REFRESH) == 0)
            fprintf('build new deflation preconditioner\n');
            IcholinvApply = @(x) ( ( ( P * ( ( ( R \ ( ((L*x)' * P)' ) )' / R )' ) ) )' * L )';
            IcholApply_build = @(x) L \ (A_II * (x' / L)');
            s = size(A_II, 1);
            opts_eigs = struct('Tolerance',1e-8,'MaxIterations',5000);

            % Shared eigensolve: smallest sm_eig+1 eigenpairs of T_sym.
            % * First sm_eig eigvecs feed the 'two_level_exact' variant.
            % * The (sm_eig+1)-th eigenvalue is the lower bound of the
            %   Chebyshev rejection interval for 'sketch_tent_chebychev'.
            % eigs convention: handle applies T_sym^{-1}; 'smallestabs'
            % returns eigvals of T_sym (the implicit operator).
            [Vsmall_full, Dsmall_full] = eigs(IcholinvApply, numIN, ...
                                              sm_eig + 1, 'smallestabs', opts_eigs);
            [d_small_sorted, ord_small] = sort(real(diag(Dsmall_full)), 'ascend');
            Vsmall_full = Vsmall_full(:, ord_small);
            lam_min_T = d_small_sorted(sm_eig + 1);
            % lam_max_T: forward T_sym + 'largestabs' returns eigvals of T_sym.
            lam_max_T = real(eigs(IcholApply_build, numIN, 1, 'largestabs', opts_eigs));

            % --- Standalone bucket: ICHOL + deflation ---
            for vi = 1:num_standalone
                re = standalone_variants(vi).code;
                switch re
                    case 0  % two_level_exact
                        Vsmall = Vsmall_full(:, 1:sm_eig);
                        [Vsmall,~] = qr(Vsmall, 0);
                        if lg_eig > 0
                            [Vlarge, ~] = eigs(IcholApply_build, numIN, lg_eig, 'largestabs', opts_eigs);
                            [Vlarge,~] = qr(Vlarge, 0);
                            Vtmp = [Vlarge Vsmall];
                        else
                            Vtmp = Vsmall;
                        end
                        [Vtmp,~] = qr(Vtmp, 0);
                        V_all{vi} = Vtmp;
                    case 3  % two_level_sketch_tent_chebychev
                        T_sparse = build_Tsym_sparse(L, Lt, A_II, drop_rel_tol);
                        % Natural aggregation (no target_nc) — let nc_T fall
                        % out of the strength graph + default maxAggSize.
                        % Then sketch with a Gaussian to 2*sm_eig columns.
                        [Pt_T, nc_T] = tentative_prolongator(T_sparse, tent_theta);
                        sketch_width = 2 * sm_eig;
                        G  = randn(nc_T, sketch_width);
                        P0 = full(Pt_T * G);
                        Y  = chebyshev_apply(IcholApply_build, P0, cheb_degree, ...
                                             lam_min_T, lam_max_T);
                        V_all{vi} = orth(Y);
                    otherwise
                        error('solve_deflate_M_P_surface: unsupported standalone variant code %d', re);
                end
            end

            % --- AMG bucket: ICHOL + AMG-approximated A^{-1} ---
            % T_amg^{-1} apply: x -> L^T M^{-1} L x  (AMG hierarchy as A^{-1}).
            IcholinvApply_amg = @(x) Lt * Mapply(L * x);
            for vi = 1:num_amg
                re = amg_variants(vi).code;
                switch re
                    case 0  % two_level_amg_exact
                        [Vsmall, ~] = eigs(IcholinvApply_amg, numIN, sm_eig, 'smallestabs', opts_eigs);
                        [Vsmall,~] = qr(Vsmall, 0);
                        if lg_eig > 0
                            [Vlarge, ~] = eigs(IcholApply_build, numIN, lg_eig, 'largestabs', opts_eigs);
                            [Vlarge,~] = qr(Vlarge, 0);
                            Vtmp = [Vlarge Vsmall];
                        else
                            Vtmp = Vsmall;
                        end
                        [Vtmp,~] = qr(Vtmp, 0);
                        V_all_amg{vi} = Vtmp;
                    case 1  % two_level_amg_gaussian
                        omega = randn(s, 2 * sm_eig);
                        Vsmall = subspace_iter(IcholinvApply_amg, omega, q);
                        if lg_eig > 0
                            omega = randn(s, 2 * lg_eig);
                            Vlarge = subspace_iter(IcholApply_build, omega, q);
                            Vtmp = [Vlarge Vsmall];
                        else
                            Vtmp = Vsmall;
                        end
                        [Vtmp,~] = qr(Vtmp, 0);
                        V_all_amg{vi} = Vtmp;
                    case 2  % two_level_amg_sjlt
                        omega = sjlt(s, 2 * sm_eig, 8);
                        theta_sk = sjlt(s, 4 * sm_eig, 8)';
                        thetaVlarge = theta_sk * subspace_iter_plain(IcholinvApply_amg, omega, q);
                        [~,R_sk] = qr(thetaVlarge, 0);
                        invR_sk = inv(R_sk);
                        Romega = chol(invR_sk' * (omega' * subspace_iter_plain(IcholinvApply_amg, ...
                                       subspace_iter_plain(IcholinvApply_amg, omega*invR_sk, q), q)));
                        Romega = Romega * R_sk;
                        V_fun_amg   = @(x) subspace_iter_plain(IcholinvApply_amg, omega*(Romega\x), q);
                        V_fun_amg_t = @(x) ((subspace_iter_plain(IcholinvApply_amg, x, q)'*omega)/Romega)';
                        Vstruct_amg = struct( ...
                            'V_fun',   V_fun_amg, ...
                            'V_fun_t', V_fun_amg_t, ...
                            'l',       size(Romega,1), ...
                            'n',       s);
                        V_all_amg{vi} = Vstruct_amg;
                    otherwise
                        error('solve_deflate_M_P_surface: unsupported amg variant code %d', re);
                end
            end
        end

        if visualize_eigs
            if snap_ptr < numel(snapshot_steps) && n == snapshot_steps(snap_ptr+1)
                snap_ptr = snap_ptr + 1;
                snapshot_times(end+1) = tcur; %#ok<AGROW>

                fprintf('Computing eigenvalues at t = %.3f (snapshot %d)\n', tcur, snap_ptr);
                k = min(size(A_II,1), num_eigs);
                opts = struct('tol',1e-6,'maxit',1000);

                % K(t): largest/smallest
                eigK_large{snap_ptr} = dt*eigs(K_II, k, 'largestabs',  opts);
                eigK_small{snap_ptr} = dt*eigs(K_II, k, 'smallestabs', opts);

                % A(t): largest/smallest
                eigA_large{snap_ptr} = eigs(A_II, k, 'largestabs',  opts);
                eigA_small{snap_ptr} = eigs(A_II, k, 'smallestabs', opts);
            end
        end

        %% -------------------- SOLVE -----------------------------------------
        x0 = c(IN, n);   % warm start
        rhs_norm   = norm(rhsI);
        rhs_scaled = rhsI / rhs_norm;
        x0_scaled  = x0 / rhs_norm;

        % --------- Unpreconditioned -----------------
        if skip_unprecond
            unprecond_solver_iter = NaN;
        else
            [~, ~, ~, unprecond_solver_iter] = pcg(A_II, rhs_scaled, SOLVER_TOL, SOLVER_MAXIT, [], [], x0_scaled);
            fprintf('Unprecond: finish solving linear system in %.3f iteration\n', unprecond_solver_iter);
        end

        % --------- Ichol Preconditioned Solver -----------------
        [~, ~, ~, ichol_solver_iter] = pcg( ...
            A_II, rhs_scaled, SOLVER_TOL, SOLVER_MAXIT, L, Lt, x0_scaled);
        fprintf('Ichol: finish solving linear system in %.3f iteration\n', ichol_solver_iter);

        % --------- AMG Preconditioned Solver (ICHOL smoother) -----------------
        [~, ~, ~, amg_iter] = pcg(A_II, rhs_scaled, SOLVER_TOL, SOLVER_MAXIT, Mapply, [], x0_scaled);
        Astat.amg_precond_solver_its(n) = amg_iter;
        fprintf('AMG (ICHOL smoother): finish solving linear system in %.3f iteration\n', amg_iter);

        % --------- Chol Preconditioned Solver -----------------
        [c_in, flag, relres, chol_solver_iter] = pcg( ...
            A_II, rhs_scaled, SOLVER_TOL, SOLVER_MAXIT, invApply, [], x0_scaled);
        fprintf('Direct Inverse: finish solving linear system in %.3f iteration\n', chol_solver_iter);

        % --------- Two Level Preconditioned Solver (standalone bucket) ---------
        IcholApply_def = @(x) L \ ( A_II * ( Lt \ x ) );
        for vi = 1:num_standalone
            re = standalone_variants(vi).code;
            vn = standalone_variants(vi).name;
            [Papply_vi, ~, ~] = deflation_P_apply(V_all{vi}, IcholApply_def, tau, [], re);
            Bapply_vi = @(r) Lt \ ( Papply_vi( L \ r ) );
            [~, ~, ~, iter_vi] = pcg(A_II, rhs_scaled, SOLVER_TOL, SOLVER_MAXIT, @(r) Bapply_vi(r), [], x0_scaled);
            fprintf('two level precond [%s]: finish solving linear system in %.3f iteration\n', vn, iter_vi);
            Astat.([vn '_solver_its'])(n) = iter_vi;
        end

        % --------- ICHOL + AMG-deflation Two Level Preconditioned Solver (amg bucket) ---------
        for vi = 1:num_amg
            re = amg_variants(vi).code;
            vn = amg_variants(vi).name;
            [Papply_vi, ~, ~] = deflation_P_apply(V_all_amg{vi}, IcholApply_def, tau, [], re);
            Bapply_vi = @(r) Lt \ ( Papply_vi( L \ r ) );
            [~, ~, ~, iter_vi] = pcg(A_II, rhs_scaled, SOLVER_TOL, SOLVER_MAXIT, @(r) Bapply_vi(r), [], x0_scaled);
            fprintf('ichol+amg two level [%s]: finish solving linear system in %.3f iteration\n', vn, iter_vi);
            Astat.([vn '_solver_its'])(n) = iter_vi;
        end

        if flag ~= 0
            warning('linear solve failed at time step %d (flag = %d).', n, flag);
        end

        c(IN, n+1) = c_in * rhs_norm;

        % --- Statistics ---
        Astat.unprecond_solver_its(n) = unprecond_solver_iter;
        Astat.ichol_solver_its(n) = ichol_solver_iter;
        Astat.chol_solver_its(n) = chol_solver_iter;
        Astat.relres(n)     = relres;
        Astat.flags(n)      = flag;
        if n == 1
            A_prev = A_II;
            A_1 = A_II;
        else
            Astat.ReldiffF(n) = norm(A_II / norm(A_II,'fro') - A_prev / norm(A_prev, 'fro'), 'fro');
            Astat.RelInitdiffF(n) = norm(A_II / norm(A_II,'fro') - A_1 / norm(A_1, 'fro'), 'fro');
            Omega = randn(size(A_II,1),10)/sqrt(10);
            AinvOmega = A_II \ Omega;
            Astat.InvRelDiff(n) = norm(invApply(Omega) - AinvOmega,'fro') / norm(AinvOmega,'fro');
            V = V_all{exact_vi};
            Astat.LowRankInvRelDiff(n) = norm(A_II \ (V*(V'*Omega) - Omega),'fro') / norm(AinvOmega,'fro');
            A_prev = A_II;
        end

        % Memory cleanup
        clear K_II K_IB Vscale Vii Vib kappa_e;
    end

    %% ---------------------------- Save results --------------------------------
    tgrid = (1:Tstep-1) * dt;

    % Unpreconditioned iterations plot
    if ~skip_unprecond
        f = figure('Visible','off');
        plot(tgrid, Astat.unprecond_solver_its, '-o'); grid on;
        xlabel('t_n'); ylabel('iterations');
        title(sprintf('%s | %s  (ICHOL=%d, Deflat=%d)', ...
            strrep(cfg.name,'_',' '), cfg.kappa_label, ICHOL_PREC_REFRESH, DEFLAT_PREC_REFRESH));
        exportgraphics(f, fullfile(save_dir, 'unprecond_solver_iterations.png'), 'Resolution', 180);
        close(f);
    end

    % Ichol iterations plot
    f = figure('Visible','off');
    plot(tgrid, Astat.ichol_solver_its, '-o'); grid on;
    xlabel('t_n'); ylabel('iterations');
    title(sprintf('%s | %s  (ICHOL=%d, Deflat=%d)', ...
        strrep(cfg.name,'_',' '), cfg.kappa_label, ICHOL_PREC_REFRESH, DEFLAT_PREC_REFRESH));
    exportgraphics(f, fullfile(save_dir, 'ichol_solver_iterations.png'), 'Resolution', 180);
    close(f);

    % Chol iterations plot
    f = figure('Visible','off');
    plot(tgrid, Astat.chol_solver_its, '-o'); grid on;
    xlabel('t_n'); ylabel('iterations');
    title(sprintf('%s | %s  (ICHOL=%d, Deflat=%d)', ...
        strrep(cfg.name,'_',' '), cfg.kappa_label, ICHOL_PREC_REFRESH, DEFLAT_PREC_REFRESH));
    exportgraphics(f, fullfile(save_dir, 'chol_solver_iterations.png'), 'Resolution', 180);
    close(f);

    % AMG (ICHOL smoother) iterations plot
    f = figure('Visible','off');
    plot(tgrid, Astat.amg_precond_solver_its, '-o'); grid on;
    xlabel('t_n'); ylabel('iterations');
    title(sprintf('%s | %s  AMG-ICHOL  (AMG=%d, Deflat=%d)', ...
        strrep(cfg.name,'_',' '), cfg.kappa_label, AMG_PREC_REFRESH, DEFLAT_PREC_REFRESH));
    exportgraphics(f, fullfile(save_dir, 'amg_solver_iterations.png'), 'Resolution', 180);
    close(f);

    % Per-variant standalone two-level iterations plots
    for vi = 1:num_standalone
        vn = standalone_variants(vi).name;
        field = [vn '_solver_its'];
        f = figure('Visible','off');
        plot(tgrid, Astat.(field), '-o'); grid on;
        xlabel('t_n'); ylabel('iterations');
        title(sprintf('%s | %s [%s]  (ICHOL=%d, Deflat=%d)', ...
            strrep(cfg.name,'_',' '), cfg.kappa_label, strrep(vn,'_',' '), ...
            ICHOL_PREC_REFRESH, DEFLAT_PREC_REFRESH));
        exportgraphics(f, fullfile(save_dir, [vn '_solver_iterations.png']), 'Resolution', 180);
        close(f);
    end

    % Per-variant ICHOL+AMG two-level iterations plots
    for vi = 1:num_amg
        vn = amg_variants(vi).name;
        field = [vn '_solver_its'];
        f = figure('Visible','off');
        plot(tgrid, Astat.(field), '-o'); grid on;
        xlabel('t_n'); ylabel('iterations');
        title(sprintf('%s | %s [%s]  (ICHOL=%d, AMG=%d, Deflat=%d)', ...
            strrep(cfg.name,'_',' '), cfg.kappa_label, strrep(vn,'_',' '), ...
            ICHOL_PREC_REFRESH, AMG_PREC_REFRESH, DEFLAT_PREC_REFRESH));
        exportgraphics(f, fullfile(save_dir, [vn '_solver_iterations.png']), 'Resolution', 180);
        close(f);
    end

    % All-solvers comparison plot
    f = figure('Visible','off', 'Position', [100 100 900 500]);
    hold on;
    plot(tgrid, Astat.ichol_solver_its, '--', 'DisplayName', 'ichol');
    plot(tgrid, Astat.amg_precond_solver_its, ':', 'DisplayName', 'amg-ichol');
    plot(tgrid, Astat.chol_solver_its, '-.', 'DisplayName', 'chol');
    var_colors = lines(num_standalone);
    for vi = 1:num_standalone
        vn = standalone_variants(vi).name;
        field = [vn '_solver_its'];
        plot(tgrid, Astat.(field), '-', 'Color', var_colors(vi,:), ...
            'DisplayName', strrep(vn, '_', ' '));
    end
    amg_var_colors = lines(num_amg + 3);
    for vi = 1:num_amg
        vn = amg_variants(vi).name;
        field = [vn '_solver_its'];
        plot(tgrid, Astat.(field), '--', 'Color', amg_var_colors(vi+3,:), ...
            'DisplayName', strrep(vn, '_', ' '));
    end
    hold off; grid on;
    xlabel('t_n'); ylabel('PCG iterations');
    title(sprintf('%s | %s  (ICHOL=%d, Deflat=%d)', ...
        strrep(cfg.name,'_',' '), cfg.kappa_label, ICHOL_PREC_REFRESH, DEFLAT_PREC_REFRESH));
    legend('Location', 'best', 'FontSize', 7);
    exportgraphics(f, fullfile(save_dir, 'all_solvers_comparison.png'), 'Resolution', 180);
    close(f);

    % Step-to-step change plot
    f = figure('Visible','off');
    plot(tgrid, Astat.ReldiffF, '-o'); grid on;
    xlabel('t_n'); ylabel('||A_i - A_{i-1}||_F / ||A_prev||_F');
    title(sprintf('%s | %s: step-to-step change', strrep(cfg.name,'_',' '), cfg.kappa_label));
    exportgraphics(f, fullfile(save_dir, 'relative_step_to_step_change.png'), 'Resolution', 180);
    close(f);

    % Diff from Initial plot
    f = figure('Visible','off');
    plot(tgrid, Astat.RelInitdiffF, '-o'); grid on;
    xlabel('t_n'); ylabel('||A_i - A_1||_F / ||A_1||_F');
    title(sprintf('%s | %s: diff from initial', strrep(cfg.name,'_',' '), cfg.kappa_label));
    exportgraphics(f, fullfile(save_dir, 'diff_from_initial.png'), 'Resolution', 180);
    close(f);

    % Direct Inv Change Plot
    f = figure('Visible','off');
    plot(tgrid, Astat.InvRelDiff, '-o'); grid on;
    xlabel('t_n'); ylabel('||A_1^{-1} \Omega - A_i^{-1} \Omega||_F / ||A_i^{-1} \Omega||_F');
    title(sprintf('%s | %s: relative inverse difference', strrep(cfg.name,'_',' '), cfg.kappa_label));
    exportgraphics(f, fullfile(save_dir, 'relative_inverse_difference.png'), 'Resolution', 180);
    close(f);

    % Low Rank Inv Difference Plot
    f = figure('Visible','off');
    plot(tgrid, Astat.LowRankInvRelDiff, '-o'); grid on;
    xlabel('t_n'); ylabel('||A_1^{-1} (P_v - I) \Omega||_F / ||A_i^{-1} \Omega||_F');
    title(sprintf('%s | %s: low rank inverse difference', strrep(cfg.name,'_',' '), cfg.kappa_label));
    exportgraphics(f, fullfile(save_dir, 'low_rank_inverse_difference.png'), 'Resolution', 180);
    close(f);

    % CSVs
    if ~skip_unprecond
        writematrix(Astat.unprecond_solver_its, fullfile(save_dir, 'unprecond_solver_iterations.csv'));
    end
    writematrix(Astat.ichol_solver_its, fullfile(save_dir, 'ichol_solver_iterations.csv'));
    writematrix(Astat.amg_precond_solver_its, fullfile(save_dir, 'amg_solver_iterations.csv'));
    writematrix(Astat.chol_solver_its, fullfile(save_dir, 'chol_solver_iterations.csv'));
    for vi = 1:num_standalone
        vn = standalone_variants(vi).name;
        field = [vn '_solver_its'];
        writematrix(Astat.(field), fullfile(save_dir, [vn '_solver_iterations.csv']));
    end
    for vi = 1:num_amg
        vn = amg_variants(vi).name;
        field = [vn '_solver_its'];
        writematrix(Astat.(field), fullfile(save_dir, [vn '_solver_iterations.csv']));
    end

    if visualize_eigs
        %% ---- A(t), largest eigs ----
        for k = 1:numel(snapshot_steps)
            lam = eigA_large{k};
            if isempty(lam), continue; end

            lam = sort(real(lam), 'descend');
            lam = max(lam, 1e-12);

            fig = figure;
            semilogy(1:numel(lam), lam, '.-');
            xlabel('Index i');
            ylabel('Eigenvalue \lambda_i (log scale)');
            title(sprintf('ESD of A(t) (largest) at t = %.3f', snapshot_times(k)));
            grid on;

            fname = sprintf('%s/A_largest_t%.3f', save_dir, snapshot_times(k));
            saveas(fig, [fname '.png']);
            saveas(fig, [fname '.fig']);
            close(fig);
        end

        %% ---- A(t), smallest eigs ----
        for k = 1:numel(snapshot_steps)
            lam = eigA_small{k};
            if isempty(lam), continue; end

            lam = sort(real(lam), 'descend');
            lam = max(lam, 1e-12);

            fig = figure;
            semilogy(1:numel(lam), lam, '.-');
            xlabel('Index i');
            ylabel('Eigenvalue \lambda_i (log scale)');
            title(sprintf('ESD of A(t) (smallest) at t = %.3f', snapshot_times(k)));
            grid on;

            fname = sprintf('%s/A_smallest_t%.3f', save_dir, snapshot_times(k));
            saveas(fig, [fname '.png']);
            saveas(fig, [fname '.fig']);
            close(fig);
        end

        %% ---- K(t), smallest eigs ----
        for k = 1:numel(snapshot_steps)
            lam = eigK_small{k};
            if isempty(lam), continue; end

            lam = sort(real(lam), 'descend');
            lam = max(lam, 1e-12);

            fig = figure;
            semilogy(1:numel(lam), lam, '.-');
            xlabel('Index i');
            ylabel('Eigenvalue \lambda_i (log scale)');
            title(sprintf('ESD of K(t) (smallest) at t = %.3f', snapshot_times(k)));
            grid on;

            fname = sprintf('%s/K_smallest_t%.3f', save_dir, snapshot_times(k));
            saveas(fig, [fname '.png']);
            saveas(fig, [fname '.fig']);
            close(fig);
        end

        if ~isempty(snapshot_steps)
            largest_eigs  = eigs(msh.D_II, min(size(msh.D_II,1), num_eigs), 'largestabs',  struct('tol',1e-6,'maxit',1000));
            smallest_eigs = eigs(msh.D_II, min(size(msh.D_II,1), num_eigs), 'smallestabs', struct('tol',1e-6,'maxit',1000));

            lam_largest  = sort(real(largest_eigs),  'descend');
            lam_smallest = sort(real(smallest_eigs), 'descend');

            lam_largest  = max(lam_largest,  1e-12);
            lam_smallest = max(lam_smallest, 1e-12);

            % Largest
            fig = figure;
            semilogy(1:numel(lam_largest), lam_largest, '.-');
            xlabel('Index i');
            ylabel('Largest Eigenvalue \lambda_i (log scale)');
            title('ESD of M (= D_{II}) (largest)');
            grid on;

            saveas(fig, fullfile(save_dir, 'M_largest.png'));
            saveas(fig, fullfile(save_dir, 'M_largest.fig'));
            close(fig);

            % Smallest
            fig = figure;
            semilogy(1:numel(lam_smallest), lam_smallest, '.-');
            xlabel('Index i');
            ylabel('Smallest Eigenvalue \lambda_i (log scale)');
            title('ESD of M (= D_{II}) (smallest)');
            grid on;

            saveas(fig, fullfile(save_dir, 'M_smallest.png'));
            saveas(fig, fullfile(save_dir, 'M_smallest.fig'));
            close(fig);
        end
    end

    %% ---------------------------- Kappa animation ----------------------------
    if visualize_kappa
        gifpath = fullfile(save_dir, 'kappa_animation.gif');
        if exist(gifpath, 'file'), delete(gifpath); end

        % Pass 1: compute consistent color limits across all timesteps
        clo = Inf;  chi = -Inf;
        for n = 1:Tstep-1
            kn  = kappaFun(msh.p(:,1), msh.p(:,2), msh.p(:,3), n * dt);
            clo = min(clo, min(kn));
            chi = max(chi, max(kn));
        end

        % Pass 2: render one frame per timestep and append to GIF
        fig = figure('Visible','off', 'Color','w');
        ax  = axes('Parent', fig);
        colormap(ax, parula);
        colorbar(ax);

        for n = 1:Tstep-1
            kn = kappaFun(msh.p(:,1), msh.p(:,2), msh.p(:,3), n * dt);
            % 3D surface plot with kappa as face color
            h  = trisurf(msh.t, msh.p(:,1), msh.p(:,2), msh.p(:,3), kn, ...
                     'Parent', ax, 'FaceColor', 'interp', 'EdgeColor', 'none');
            if clo < chi
                clim(ax, [clo, chi]);
            end
            axis(ax, 'equal');
            xlabel(ax, 'x');  ylabel(ax, 'y');  zlabel(ax, 'z');
            title(ax, sprintf('%s | %s   t = %.3f', ...
                strrep(cfg.name,'_',' '), cfg.kappa_label, n * dt));
            view(ax, [-30, 30]);
            drawnow;
            exportgraphics(fig, gifpath, 'Append', true);
            delete(h);
        end
        close(fig);
        fprintf('Saved kappa animation to %s\n', gifpath);
    end
end

function kvec = generate_kvec_3d(K)
%GENERATE_KVEC_3D  K wavenumber triples (kx,ky,kz) sorted by ascending frequency.
%   kvec = generate_kvec_3d(K) returns a K x 3 matrix of non-negative integer
%   wavenumber triples with (kx,ky,kz) ~= (0,0,0), sorted by kx^2+ky^2+kz^2.
    candidates = [];
    maxk = ceil((2*K)^(1/3)) + 2;
    for kx = 0:maxk
        for ky = 0:maxk
            for kz = 0:maxk
                if kx == 0 && ky == 0 && kz == 0, continue; end
                candidates = [candidates; kx ky kz kx^2+ky^2+kz^2]; %#ok<AGROW>
            end
        end
    end
    [~, idx] = sortrows(candidates, [4 1 2]);
    kvec = candidates(idx(1:K), 1:3);
end

function T_sparse = build_Tsym_sparse(L, Lt, A, drop_rel_tol)
%BUILD_TSYM_SPARSE  Materialize Tsym = L^{-1} A L^{-T}, symmetrize, drop near-zeros.
%   The ichol(nofill) factor L is sparse but L^{-1} is generally dense, so
%   forming Tsym uses an O(n^2) dense intermediate.
    Tdense = (L \ full(A)) / Lt;
    Tdense = 0.5 * (Tdense + Tdense.');
    cutoff = drop_rel_tol * max(abs(Tdense(:)));
    Tdense(abs(Tdense) < cutoff) = 0;
    T_sparse = sparse(Tdense);
end

function v = chebyshev_apply(Afun, r, m, lam_min, lam_max)
%CHEBYSHEV_APPLY  Apply T_m(Abar) to r via the three-term recurrence.
%   Abar = (2 A - (lam_max + lam_min) I) / (lam_max - lam_min).
%   Eigenvalues of A inside [lam_min, lam_max] are damped by T_m (|T_m| <= 1);
%   eigenvalues outside that interval are amplified (high-pass filter when
%   [lam_min, lam_max] brackets the rejected upper part of the spectrum).
%   Afun may be a matrix or a function handle X -> A*X (block input).
    if ~(isscalar(m) && m == floor(m) && m >= 0)
        error('chebyshev_apply:badDegree', 'm must be a non-negative integer.');
    end
    if ~(isscalar(lam_min) && isscalar(lam_max) && ...
         isfinite(lam_min) && isfinite(lam_max) && lam_min < lam_max)
        error('chebyshev_apply:badInterval', 'Need finite scalar lam_min < lam_max.');
    end
    if isnumeric(Afun)
        Aop = @(X) Afun * X;
    else
        Aop = Afun;
    end
    c = 0.5 * (lam_max + lam_min);
    d = 0.5 * (lam_max - lam_min);
    t_prev = r;
    if m == 0
        v = t_prev;
        return;
    end
    t_curr = (Aop(r) - c * r) / d;
    for k = 2:m
        t_next = (2 / d) * (Aop(t_curr) - c * t_curr) - t_prev;
        t_prev = t_curr;
        t_curr = t_next;
    end
    v = t_curr;
end
