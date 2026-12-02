%TEST_SUBSPACE_CAPTURE  Polynomial-filter capture study on SPD test matrices.
%
%   Compares two polynomial families applied to a starting block P0 for
%   capturing the smallest k eigenvectors of an operator Z:
%
%     1) Plain damped power: (I - Z/lam_max)^i  P0
%        (implemented via src.precond.min_subspace_iter with
%         Dinv = (1/lam_max)*1, omega = 1, reorth = false).
%
%     2) Chebyshev high-pass: T_i(Zbar) P0,  where
%        Zbar = (2 Z - (lam_max + lam_min) I) / (lam_max - lam_min)
%        and [lam_min, lam_max] brackets the *rejected* upper part of Z's
%        spectrum.  Implemented via chebyshev_apply (this folder).
%
%   Both polynomials share the same starting block P0 and the same spectral
%   bounds, so the per-degree convergence gap is read directly off the plot.
%
%   Sweep:
%     Z          : { A, T_sym = L^{-1} A L^{-T} }   (L = ichol(A))
%     P0_kind    : { gaussian, tent, sketched_tent }
%     polynomial : { power_iz, chebyshev }
%     degree i   : [0 1 2 3 5 8 12 16 20 30 50]
%
%   Spectral bounds are *exact*: lam_min taken from cached eigenvalue D,
%   lam_max computed (and cached) via eigs(..., 'largestabs').
%
%   Matrices (the ones whose ground-truth caches exist under data/):
%     - ball_surface_polar_cap_t1
%     - koch_snowflake_stochastic_hotspots_t1
%     - naca0012_pressure_side_switch_t1
%     - MathWorks/Kuu
%     - Oberwolfach/t2dal_e
%     - Bai/mhd4800b
%
%   Each matrix is loaded directly from its cached .mat file in this folder's
%   data/ tree (populated by load_linear_system.m). The Z = T_sym branch is
%   skipped for any matrix lacking the cached <name>_ichol_eigs1000.mat
%   ground-truth file (run load_linear_system first).

thisFileDir = fileparts(mfilename('fullpath'));
repoRoot    = fileparts(thisFileDir);
addpath(repoRoot);
addpath(thisFileDir);
import src.precond.*

%% --- Tunable parameters ----------------------------------------------------
k            = 500;
m            = 2 * k;
degrees      = [0 1 2 3 5 8 12 16 20 30 50];
theta        = 0.05;
maxAggSize   = 16;
seed         = 1;
drop_rel_tol = 1e-8;   % sparsification cutoff for Tsym = L^{-1} A L^{-T}

outDir     = fullfile(thisFileDir, 'test_subspace_capture');
if ~isfolder(outDir), mkdir(outDir); end
csvPath    = fullfile(outDir, 'results.csv');

%% --- Test problems ---------------------------------------------------------
%   Each row: { short_name, A_mat_cache, A_eigs_cache, T_eigs_cache }.
%   All paths are relative to this script's folder.
problems = { ...
    'ball_polar_cap_t1', ...
        fullfile('data','ball_surface_polar_cap_t1','ball_surface_polar_cap_t1.mat'), ...
        fullfile('data','ball_surface_polar_cap_t1','ball_surface_polar_cap_t1_eigs1000.mat'), ...
        fullfile('data','ball_surface_polar_cap_t1','ball_surface_polar_cap_t1_ichol_eigs1000.mat'); ...
    'koch_stochastic_hotspots_t1', ...
        fullfile('data','koch_snowflake_stochastic_hotspots_t1','koch_snowflake_stochastic_hotspots_t1.mat'), ...
        fullfile('data','koch_snowflake_stochastic_hotspots_t1','koch_snowflake_stochastic_hotspots_t1_eigs1000.mat'), ...
        fullfile('data','koch_snowflake_stochastic_hotspots_t1','koch_snowflake_stochastic_hotspots_t1_ichol_eigs1000.mat'); ...
    'naca0012_pressure_side_switch_t1', ...
        fullfile('data','naca0012_pressure_side_switch_t1','naca0012_pressure_side_switch_t1.mat'), ...
        fullfile('data','naca0012_pressure_side_switch_t1','naca0012_pressure_side_switch_t1_eigs1000.mat'), ...
        fullfile('data','naca0012_pressure_side_switch_t1','naca0012_pressure_side_switch_t1_ichol_eigs1000.mat'); ...
    'kuu', ...
        fullfile('data','kuu','kuu.mat'), ...
        fullfile('data','kuu','kuu_eigs1000.mat'), ...
        fullfile('data','kuu','kuu_ichol_eigs1000.mat'); ...
    't2dal_e', ...
        fullfile('data','t2dal_e','t2dal_e.mat'), ...
        fullfile('data','t2dal_e','t2dal_e_eigs1000.mat'), ...
        fullfile('data','t2dal_e','t2dal_e_ichol_eigs1000.mat'); ...
    'mhd4800b', ...
        fullfile('data','mhd4800b','mhd4800b.mat'), ...
        fullfile('data','mhd4800b','mhd4800b_eigs1000.mat'), ...
        fullfile('data','mhd4800b','mhd4800b_ichol_eigs1000.mat'); ...
};

P0_kinds_A    = {'gaussian', 'tent_A', 'sketched_tent_A'};
P0_kinds_Tsym = {'gaussian', 'tent_A', 'sketched_tent_A', 'tent_T', 'sketched_tent_T'};
poly_kinds    = {'power_iz', 'chebyshev'};
Z_kinds       = {'A', 'Tsym'};

%% --- CSV header ------------------------------------------------------------
fid = fopen(csvPath, 'w');
fprintf(fid, ['matrix,Z,P0_kind,P0_ncols,polynomial,degree,', ...
              'max_residual,mean_residual,n_res_below_1pct,', ...
              'n_res_below_0p1pct,capture_frac_1pct,max_principal_angle,', ...
              'time_seconds\n']);
fclose(fid);

all_rows = [];

%% --- Run each problem ------------------------------------------------------
for ip = 1:size(problems, 1)
    name        = problems{ip, 1};
    matCache_A  = fullfile(thisFileDir, problems{ip, 2});
    eigsCache_A = fullfile(thisFileDir, problems{ip, 3});
    eigsCache_T = fullfile(thisFileDir, problems{ip, 4});

    if ~isfile(matCache_A)
        warning('Skipping %s: missing %s (run load_linear_system first)', ...
                name, matCache_A);
        continue;
    end
    A = load_A_cache(matCache_A);

    if ~isfile(eigsCache_A)
        warning('Skipping %s: missing %s', name, eigsCache_A);
        continue;
    end
    SA = load(eigsCache_A, 'V', 'D');
    if size(SA.V, 2) < k + 1
        warning('Skipping %s: cached A-eigs size %d < k+1 = %d', ...
                name, size(SA.V, 2), k + 1);
        continue;
    end
    V_true_A = SA.V(:, 1:k);
    lam_min_A = SA.D(k + 1);

    n = size(A, 1);
    fprintf('\n=== %s  (n = %d, k = %d) ===\n', name, n, k);

    % ichol with nofill + diagcomp fallback (verbatim from prior script).
    try
        L = ichol(A, struct('type', 'nofill'));
        ichol_kind = 'nofill';
    catch
        alpha    = max(sum(abs(A), 2) ./ diag(A)) - 2;
        diagcomp = max(alpha, 0);
        L = ichol(A, struct('type', 'nofill', 'diagcomp', diagcomp));
        ichol_kind = sprintf('nofill diagcomp=%.3g', diagcomp);
    end
    Lt = L';
    fprintf('ichol: %s   nnz(L)=%d\n', ichol_kind, nnz(L));

    Zfun_A    = @(X) A * X;
    Zfun_Tsym = @(X) L \ (A * (Lt \ X));

    % Cached lam_max for both Z choices (lazy compute on first run).
    lam_max_A = load_or_compute_lam_max(thisFileDir, name, ...
                    'A', A, n);
    lam_max_T = load_or_compute_lam_max(thisFileDir, name, ...
                    'Tsym', Zfun_Tsym, n);

    % T_sym ground truth (skip the Tsym branch if cache is absent).
    have_Tsym = isfile(eigsCache_T);
    if have_Tsym
        ST = load(eigsCache_T, 'V', 'D');
        if size(ST.V, 2) < k + 1
            warning('Skipping Tsym branch for %s: cached T-eigs size %d < k+1', ...
                    name, size(ST.V, 2));
            have_Tsym = false;
        else
            V_true_T = ST.V(:, 1:k);
            lam_min_T = ST.D(k + 1);
        end
    else
        warning('Skipping Tsym branch for %s: missing %s', name, eigsCache_T);
    end

    fprintf('Z=A    : lam_min(stop) = %.4e, lam_max = %.4e\n', ...
            lam_min_A, lam_max_A);
    if have_Tsym
        fprintf('Z=Tsym : lam_min(stop) = %.4e, lam_max = %.4e\n', ...
                lam_min_T, lam_max_T);
    end

    % Sparsified Tsym for tent_T / sketched_tent_T. Skip if Tsym branch absent.
    T_sparse = [];
    if have_Tsym
        T_sparse = build_Tsym_sparse(L, Lt, A, drop_rel_tol);
        fprintf(['Tsym sparsification: nnz=%d (%.2f%% of n^2), ', ...
                 'max|T|=%.3e, cutoff=%.3e\n'], ...
                nnz(T_sparse), 100 * nnz(T_sparse) / n^2, ...
                max(abs(nonzeros(T_sparse))), ...
                drop_rel_tol * max(abs(nonzeros(T_sparse))));
    end

    % Cache the tentative prolongators Pt_A, Pt_T once per matrix.  Both are
    % built with nc >= m so the sketched variants are genuine dimensionality
    % reductions (no rank deficit relative to the gaussian baseline).
    [Pt_A, nc_A] = build_tent_at_least(A, theta, maxAggSize, m);
    fprintf('Pt_A: nc=%d  (m=%d, maxAggSize=%d)\n', nc_A, m, maxAggSize);
    if have_Tsym
        [Pt_T, nc_T] = build_tent_at_least(T_sparse, theta, maxAggSize, m);
        fprintf('Pt_T: nc=%d  (m=%d, maxAggSize=%d)\n', nc_T, m, maxAggSize);
    else
        Pt_T = [];  nc_T = 0;
    end

    % Pre-build all P0s (one per kind, reused across Z and polynomial).
    % _T kinds require Pt_T and are skipped if Tsym branch is absent.
    all_kinds = union(P0_kinds_A, P0_kinds_Tsym, 'stable');
    P0_cache = struct();
    for ik = 1:numel(all_kinds)
        kind = all_kinds{ik};
        is_T_kind = endsWith(kind, '_T');
        if is_T_kind && ~have_Tsym, continue; end
        rng(seed);
        [P0, ncols] = build_P0(kind, Pt_A, nc_A, Pt_T, nc_T, n, m);
        P0_cache.(kind).P    = P0;
        P0_cache.(kind).nc   = ncols;
        fprintf('P0 %-17s: %d cols\n', kind, ncols);
    end

    rows = [];

    % Sweep.
    for iz = 1:numel(Z_kinds)
        Zk = Z_kinds{iz};
        if strcmp(Zk, 'A')
            Zfun    = Zfun_A;
            lam_min = lam_min_A;
            lam_max = lam_max_A;
            V_true  = V_true_A;
            P0_kinds_for_Z = P0_kinds_A;
        else
            if ~have_Tsym, continue; end
            Zfun    = Zfun_Tsym;
            lam_min = lam_min_T;
            lam_max = lam_max_T;
            V_true  = V_true_T;
            P0_kinds_for_Z = P0_kinds_Tsym;
        end

        for ik = 1:numel(P0_kinds_for_Z)
            kind = P0_kinds_for_Z{ik};
            P0   = P0_cache.(kind).P;
            ncols = P0_cache.(kind).nc;

            for ipol = 1:numel(poly_kinds)
                poly = poly_kinds{ipol};

                for id = 1:numel(degrees)
                    i_deg = degrees(id);
                    info = run_one(Zfun, P0, poly, i_deg, ...
                                   lam_min, lam_max, V_true);
                    info.matrix    = name;
                    info.Z         = Zk;
                    info.P0_kind   = kind;
                    info.P0_ncols  = ncols;
                    info.poly      = poly;
                    info.degree    = i_deg;
                    rows = [rows; info];                     %#ok<AGROW>
                end
            end
        end
    end

    print_summary_table(name, rows, k);
    plot_matrix(name, rows, outDir, k, m, degrees, P0_cache);
    append_csv(csvPath, rows, k);

    all_rows = [all_rows; rows];                              %#ok<AGROW>
end

fprintf('\nDone. Plots & CSV in: %s\n', outDir);

%% =========================================================================
%% Local helpers
%% =========================================================================
function lam_max = load_or_compute_lam_max(thisFileDir, name, kind, op, n)
%LOAD_OR_COMPUTE_LAM_MAX  Return cached lam_max(Z); compute and cache if missing.
    stem = data_stem(name);
    if strcmp(kind, 'A')
        cachePath = fullfile(thisFileDir, 'data', stem, [stem, '_lam_max.mat']);
    else
        cachePath = fullfile(thisFileDir, 'data', stem, [stem, '_lam_max_Tsym.mat']);
    end
    if isfile(cachePath)
        S = load(cachePath, 'lam_max');
        lam_max = S.lam_max;
        return;
    end
    fprintf('Computing lam_max(%s) for %s ...\n', kind, name);
    opts = struct('Tolerance', 1e-8, 'MaxIterations', 5000, ...
                  'IsFunctionSymmetric', true);
    if isnumeric(op)
        d = eigs(op, 1, 'largestabs', opts);
    else
        d = eigs(op, n, 1, 'largestabs', opts);
    end
    lam_max = real(d);
    cacheDir = fileparts(cachePath);
    if ~isfolder(cacheDir), mkdir(cacheDir); end
    save(cachePath, 'lam_max', '-v7');
end

function stem = data_stem(short_name)
%DATA_STEM  Map short matrix name -> the stem used as data/<stem>/ subdir
%           and as the file-name prefix inside that subdir.
    switch short_name
        case 'ball_polar_cap_t1',                stem = 'ball_surface_polar_cap_t1';
        case 'koch_stochastic_hotspots_t1',      stem = 'koch_snowflake_stochastic_hotspots_t1';
        case 'naca0012_pressure_side_switch_t1', stem = 'naca0012_pressure_side_switch_t1';
        case 'kuu',                              stem = 'kuu';
        case 't2dal_e',                          stem = 't2dal_e';
        case 'mhd4800b',                         stem = 'mhd4800b';
        otherwise, error('unknown matrix name: %s', short_name);
    end
end

function A = load_A_cache(matPath)
%LOAD_A_CACHE  Load a sparse SPD matrix from one of two cache layouts:
%   1) FEM caches (load_linear_system.m): variable named 'A'.
%   2) SuiteSparse downloads: variable named 'Problem' with field A.
    S = load(matPath);
    if isfield(S, 'A')
        A = S.A;
    elseif isfield(S, 'Problem') && isfield(S.Problem, 'A')
        A = sparse(S.Problem.A);
    else
        error('load_A_cache: %s contains neither A nor Problem.A', matPath);
    end
end

function [P0, ncols] = build_P0(kind, Pt_A, nc_A, Pt_T, nc_T, n, m)
%BUILD_P0  Construct a starting block of one of the supported kinds.
%
%   Consumes pre-computed tentative prolongators (Pt_A, Pt_T) — both with
%   nc >= m guaranteed by build_tent_at_least — so the 'sketched_*' branches
%   do dimensionality *reduction* (nc -> m), not rank-deficient expansion.
    switch kind
        case 'gaussian'
            P0    = randn(n, m);
            ncols = m;
        case 'tent_A'
            P0    = full(Pt_A);
            ncols = nc_A;
        case 'sketched_tent_A'
            G  = randn(nc_A, m);
            P0 = Pt_A * G;
            ncols = m;
        case 'tent_T'
            P0    = full(Pt_T);
            ncols = nc_T;
        case 'sketched_tent_T'
            G  = randn(nc_T, m);
            P0 = Pt_T * G;
            ncols = m;
        otherwise
            error('build_P0: unknown kind %s', kind);
    end
end

function [Pt, nc] = build_tent_at_least(M, theta, maxAggSize, m_min)
%BUILD_TENT_AT_LEAST  Tentative prolongator Pt with nc >= m_min.
%   nc is monotonically non-increasing in the per-aggregate cap (smaller cap
%   means more aggregates), so we binary-search the largest cap in
%   [1, maxAggSize] whose aggregation yields nc >= m_min.  Each probe calls
%   tentative_prolongator without target_nc (one aggregation pass per call).
    lo = 1;  hi = maxAggSize;
    [Pt_hi, nc_hi] = src.precond.tentative_prolongator(M, theta, hi);
    if nc_hi >= m_min
        Pt = Pt_hi;  nc = nc_hi;  return;
    end
    [Pt_lo, nc_lo] = src.precond.tentative_prolongator(M, theta, lo);
    if nc_lo < m_min
        error('build_tent_at_least:tooSmallN', ...
              'cap=1 yields nc=%d < m_min=%d (n is too small).', ...
              nc_lo, m_min);
    end
    while hi - lo > 1
        mid = floor((lo + hi) / 2);
        [Pt_mid, nc_mid] = src.precond.tentative_prolongator(M, theta, mid);
        if nc_mid >= m_min
            lo = mid;  Pt_lo = Pt_mid;  nc_lo = nc_mid;
        else
            hi = mid;  Pt_hi = Pt_mid;  nc_hi = nc_mid;  %#ok<NASGU>
        end
    end
    Pt = Pt_lo;  nc = nc_lo;
end

function T_sparse = build_Tsym_sparse(L, Lt, A, drop_rel_tol)
%BUILD_TSYM_SPARSE  Materialize Tsym = L^{-1} A L^{-T}, symmetrize, drop near-zeros.
%   The ichol(nofill) factor L is sparse but L^{-1} is generally dense, so
%   forming Tsym uses an O(n^2) dense intermediate.  Acceptable for the
%   test set (n up to a few thousand).  Lt = L' is taken as input to avoid
%   redoing the transpose inside any caller chain.
    Tdense = (L \ full(A)) / Lt;
    Tdense = 0.5 * (Tdense + Tdense.');
    cutoff = drop_rel_tol * max(abs(Tdense(:)));
    Tdense(abs(Tdense) < cutoff) = 0;
    T_sparse = sparse(Tdense);
end

function info = run_one(Zfun, P0, poly, i_deg, lam_min, lam_max, V_true)
%RUN_ONE  Apply one polynomial of degree i_deg to P0, then measure capture.
    info = struct('max_residual', NaN, 'mean_residual', NaN, ...
                  'n_res_below_1pct', NaN, 'n_res_below_0p1pct', NaN, ...
                  'capture_frac_1pct', NaN, 'max_principal_angle', NaN, ...
                  'time_seconds', NaN, 'ok', false, 'err', '');
    n = size(P0, 1);
    t0 = tic;
    try
        switch poly
            case 'chebyshev'
                Y = chebyshev_apply(Zfun, P0, i_deg, lam_min, lam_max);
                Q = orth(Y);
            case 'power_iz'
                Dinv = (1 / lam_max) * ones(n, 1);
                Q = src.precond.min_subspace_iter(Zfun, P0, i_deg, ...
                                                  Dinv, 1.0, false);
            otherwise
                error('run_one: unknown poly %s', poly);
        end
        cap = src.precond.subspace_capture(V_true, Q);
        info.max_residual        = cap.max_residual;
        info.mean_residual       = cap.mean_residual;
        info.n_res_below_1pct    = cap.n_res_below_1pct;
        info.n_res_below_0p1pct  = cap.n_res_below_0p1pct;
        info.capture_frac_1pct   = cap.n_res_below_1pct / size(V_true, 2);
        info.max_principal_angle = max(cap.principal_angles);
        info.ok = true;
    catch ME
        info.err = regexprep(ME.message, '\n.*', '');
        warning('test_subspace_capture:run_one_failed', ...
                'poly=%s i=%d failed: %s', poly, i_deg, info.err);
    end
    info.time_seconds = toc(t0);
end

function print_summary_table(name, rows, k)
%PRINT_SUMMARY_TABLE  Per-matrix stdout summary: smallest i reaching 90% capture.
    fprintf('\n--- Summary: %s ---\n', name);
    fprintf('%-7s %-13s %-10s | first i with capture>=0.9 | max_res @ max_i\n', ...
            'Z', 'P0', 'poly');
    fprintf('---------------------------------|---------------------------|--------------\n');
    Zs   = unique({rows.Z});
    P0s  = unique({rows.P0_kind});
    pls  = unique({rows.poly});
    for iz = 1:numel(Zs)
        for ik = 1:numel(P0s)
            for ip = 1:numel(pls)
                mask = strcmp({rows.Z}, Zs{iz}) & ...
                       strcmp({rows.P0_kind}, P0s{ik}) & ...
                       strcmp({rows.poly}, pls{ip});
                sub  = rows(mask);
                if isempty(sub), continue; end
                [degs, ord] = sort([sub.degree]);
                fracs = [sub.capture_frac_1pct];
                fracs = fracs(ord);
                resid = [sub.max_residual];
                resid = resid(ord);
                hit   = find(fracs >= 0.9, 1, 'first');
                if isempty(hit)
                    first_i = NaN;
                else
                    first_i = degs(hit);
                end
                last_max_res = resid(end);
                fprintf('%-7s %-13s %-10s |  %s  |  %.2e\n', ...
                        Zs{iz}, P0s{ik}, pls{ip}, ...
                        ifelse(isnan(first_i), '   not reached  ', ...
                               sprintf('     %3d        ', first_i)), ...
                        last_max_res);
            end
        end
    end
    fprintf('  (k = %d)\n', k);
end

function s = ifelse(cond, a, b)
    if cond, s = a; else, s = b; end
end

function plot_matrix(name, rows, outDir, k, m, degrees, P0_cache)
%PLOT_MATRIX  2x2 figure: rows=metric, cols=Z.  Z=A panel has 6 lines (3 P0
%             x 2 poly); Z=L^{-1}AL^{-T} panel has up to 10 lines (5 P0 x 2 poly).
    Zs       = {'A', 'Tsym'};
    Z_label  = {'A', 'L^{-1} A L^{-T}'};
    P0s_A    = {'gaussian', 'tent_A', 'sketched_tent_A'};
    P0s_T    = {'gaussian', 'tent_A', 'sketched_tent_A', 'tent_T', 'sketched_tent_T'};
    poly_set = {'power_iz', 'chebyshev'};
    P0_color = struct( ...
        'gaussian',        [0.00 0.00 0.00], ...
        'tent_A',          [0.00 0.45 0.74], ...
        'sketched_tent_A', [0.85 0.33 0.10], ...
        'tent_T',          [0.47 0.67 0.19], ...
        'sketched_tent_T', [0.49 0.18 0.56]);
    poly_style  = struct('power_iz', '--', 'chebyshev', '-');
    poly_marker = struct('power_iz', 'o',  'chebyshev', 's');

    fig = figure('Visible', 'off', 'Position', [100 100 1500 850]);
    tl = tiledlayout(fig, 2, 2, ...
                     'TileSpacing', 'compact', 'Padding', 'compact');
    metrics  = {'max_residual', 'capture_frac_1pct'};
    titles_m = {'max residual', 'capture fraction (res < 1%)'};

    for im = 1:numel(metrics)
        for iz = 1:numel(Zs)
            ax = nexttile(tl, (im - 1) * 2 + iz);
            hold(ax, 'on');
            if strcmp(Zs{iz}, 'A')
                P0s_here = P0s_A;
            else
                P0s_here = P0s_T;
            end
            handles = []; labels = {};
            for ik = 1:numel(P0s_here)
                for ip = 1:numel(poly_set)
                    mask = strcmp({rows.Z}, Zs{iz}) & ...
                           strcmp({rows.P0_kind}, P0s_here{ik}) & ...
                           strcmp({rows.poly}, poly_set{ip});
                    sub = rows(mask);
                    if isempty(sub), continue; end
                    [degs, ord] = sort([sub.degree]);
                    yvals = [sub.(metrics{im})];
                    yvals = yvals(ord);
                    h = plot(ax, degs, yvals, ...
                        'Color', P0_color.(P0s_here{ik}), ...
                        'LineStyle', poly_style.(poly_set{ip}), ...
                        'Marker', poly_marker.(poly_set{ip}), ...
                        'LineWidth', 1.4, 'MarkerSize', 5);
                    handles(end + 1) = h;                     %#ok<AGROW>
                    labels{end + 1}  = sprintf('%s / %s', ...
                                       P0s_here{ik}, poly_set{ip}); %#ok<AGROW>
                end
            end
            grid(ax, 'on');
            xlabel(ax, 'polynomial degree i');
            title(ax, sprintf('%s   (Z = %s)', ...
                              titles_m{im}, Z_label{iz}), ...
                  'Interpreter', 'tex');
            if strcmp(metrics{im}, 'max_residual')
                set(ax, 'YScale', 'log');
                ylabel(ax, 'max residual (log)');
            else
                ylabel(ax, 'capture fraction');
                ylim(ax, [0 1.02]);
            end
            % One legend per column, attached to the top-row tile of that column.
            if im == 1 && ~isempty(handles)
                legend(ax, handles, labels, ...
                       'Location', 'eastoutside', ...
                       'FontSize', 7, 'Interpreter', 'none');
            end
        end
    end

    nc_parts = {sprintf('m_gauss=%d', m)};
    if isfield(P0_cache, 'tent_A')
        nc_parts{end + 1} = sprintf('tent_A nc=%d', P0_cache.tent_A.nc);
    end
    if isfield(P0_cache, 'tent_T')
        nc_parts{end + 1} = sprintf('tent_T nc=%d', P0_cache.tent_T.nc);
    end
    sgtitle(tl, ...
        sprintf('%s   (%s, k=%d, degrees=%s)', ...
                name, strjoin(nc_parts, ', '), k, mat2str(degrees)), ...
        'Interpreter', 'none');

    outPath = fullfile(outDir, sprintf('%s_polyfilter.png', name));
    print(fig, outPath, '-dpng', '-r150');
    close(fig);
end

function append_csv(csvPath, rows, ~)
    fid = fopen(csvPath, 'a');
    for i = 1:numel(rows)
        r = rows(i);
        fprintf(fid, '%s,%s,%s,%d,%s,%d,%g,%g,%g,%g,%g,%g,%g\n', ...
                r.matrix, r.Z, r.P0_kind, r.P0_ncols, r.poly, r.degree, ...
                r.max_residual, r.mean_residual, ...
                r.n_res_below_1pct, r.n_res_below_0p1pct, ...
                r.capture_frac_1pct, r.max_principal_angle, ...
                r.time_seconds);
    end
    fclose(fid);
end
