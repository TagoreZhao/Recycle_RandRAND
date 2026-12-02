% RUN_BENCHMARK  Solver benchmark: deflate_M_P on NACA 0012 airfoil geometry.
%
% Runs the M*P deflation-preconditioned PCG solver on a domain surrounding
% a NACA 0012 airfoil enclosed in a large far-field circle.  The airfoil's
% thin profile, sharp trailing edge, and large far-field create highly
% anisotropic features that stress preconditioners.
%
% Solver set (matches report/ball_surface and report/koch_snowflake):
%   baselines           : unprecond, ichol, amg-ichol (AMG w/ ICHOL smoother), chol
%   standalone bucket   : two_level_exact (code 0), two_level_sketch_tent_chebychev (code 3)
%   amg bucket          : two_level_amg_exact (0), two_level_amg_gaussian (1), two_level_amg_sjlt (2)
%
% Usage:
%   1. cd to repo root, run `setup`
%   2. cd report/naca0012
%   3. run_benchmark

thisFileDir = fileparts(mfilename('fullpath'));
repoRoot    = fileparts(fileparts(thisFileDir));   % two levels up
addpath(repoRoot);
import src.discretization.*
import src.precond.*
clc; rng(1);

%% ======================== Shared hyperparameters ========================
params.sm_eig  = 500;               % number of smallest eigenvalues to capture for deflation subspace
params.lg_eig  = 0;                 % number of largest eigenvalues to capture (0 = disabled)
params.tau     = 0.5;               % damping parameter for deflation projector
params.q       = 2;                 % number of power-iteration rounds in subspace iteration
% --- Sketched tentative prolongator + Chebyshev (standalone code 3) ---
params.tent_theta            = 0.05;        % strength threshold for tentative_prolongator
params.tent_target_nc_factor = 2;           % target_nc = factor * sm_eig (matches 2*sm_eig sketch width)
params.cheb_degree           = 12;          % Chebyshev polynomial degree
params.drop_rel_tol          = 1e-8;        % sparsification cutoff for Tsym = L^{-1} A L^{-T}
params.SOLVER_TOL   = 1e-8;         % PCG relative residual tolerance
params.SOLVER_MAXIT = 1e5;          % PCG maximum iterations per solve
params.ICHOL_PREC_REFRESH    = 1;   % rebuild ICHOL preconditioner every N timesteps
params.AMG_PREC_REFRESH      = 1;   % rebuild AMG preconditioner (hierarchy) every N timesteps
% --- AMG hyperparameters (forwarded to make_amg_preconditioner) ---
params.amg.maxLevels     = 3;       % number of multigrid levels
params.amg.minCoarseSize = 800;     % stop coarsening when level size <= this
params.amg.theta         = 0.05;    % strength-of-connection threshold
params.amg.omegaInterp   = 4/3;     % prolongation smoothing weight (0 = tentative P)
params.amg.preSmooth     = 1;       % pre-smoothing sweeps per V-cycle level
params.amg.postSmooth    = 1;       % post-smoothing sweeps per V-cycle level
params.amg.maxAggSize    = 16;      % max nodes per aggregate
params.amg.coarseSolve   = 'chol';  % 'chol' | 'backslash' on coarsest level
params.DEFLAT_PREC_REFRESH   = 100; % rebuild deflation subspace every N timesteps
params.DINVERSE_PREC_REFRESH = 100; % rebuild (A)^{-1} factor every N timesteps
params.dt    = 1;                   % time-step size (backward Euler-Maruyama)
params.Tstep = 100;                 % total number of time steps
params.sigma = 0.3;                 % noise magnitude in additive SPDE
params.Kmodes = 10;                 % number of KL cosine modes for stochastic forcing
% --- Variant lists (two buckets) ---
%   standalone: ICHOL + deflation (codes 0=exact, 3=sketch_tent_chebychev)
%   amg:        ICHOL + AMG-deflation (codes 0=exact, 1=Gaussian, 2=SJLT)
params.standalone_variants = struct( ...
    'code', {0,                     3}, ...
    'name', {'two_level_exact',     'two_level_sketch_tent_chebychev'});
params.amg_variants = struct( ...
    'code', {0,                        1,                          2}, ...
    'name', {'two_level_amg_exact',    'two_level_amg_gaussian',   'two_level_amg_sjlt'});
params.snapshot_steps = [3];         % timesteps at which to capture eigenvalue snapshots
params.num_eigs = 1000;              % number of eigenvalues to compute in snapshot analysis
params.visualize_kappa = false;       % save kappa field heatmap per kappa function
params.visualize_mesh  = false;      % save mesh triplot to results/
params.visualize_eigs  = false;       % compute & plot eigenvalue distribution snapshots

%% ======================== NACA 0012 airfoil mesh ========================
hlead  = 0.01;   % element size at leading edge
htrail = 0.01;   % element size at trailing edge
hmax   = 0.05;   % max element size in far field
circx  = 2;      % x-centre of far-field circle
circr  = 4;      % radius of far-field circle

fprintf('\n--- Building NACA 0012 mesh (hlead=%.4g, htrail=%.4g, hmax=%.4g) ---\n', ...
        hlead, htrail, hmax);

if ~params.visualize_mesh
    prev_fig_vis = get(0, 'DefaultFigureVisible');
    set(0, 'DefaultFigureVisible', 'off');
end

msh = build_naca0012_mesh(hlead, htrail, hmax, circx, circr, {});

if ~params.visualize_mesh
    set(0, 'DefaultFigureVisible', prev_fig_vis);
    close all;
end

fprintf('  DOFs: %d (interior: %d, boundary: %d)\n', msh.N, msh.numIN, msh.numB);

%% ======================== Boundary conditions ===========================
% Pure Dirichlet: hot airfoil surface, cold far-field
cn = sparse(msh.N, 1);
if isfield(msh, 'airfoil'),  cn(msh.airfoil)  = 1.0; end   % hot airfoil surface
if isfield(msh, 'farfield'), cn(msh.farfield) = 0.0; end   % cold far-field

fN       = zeros(msh.N, 1);
neu_mask = false(msh.N, 1);

%% ======================== Domain geometry parameters ====================
cx = mean(msh.p(:,1));
cy = mean(msh.p(:,2));
sx = (max(msh.p(:,1)) - min(msh.p(:,1))) / 2;
sy = (max(msh.p(:,2)) - min(msh.p(:,2))) / 2;
sr = min(sx, sy);

%% ======================== Variant names ================================
standalone_variant_names = {params.standalone_variants.name};
amg_variant_names        = {params.amg_variants.name};
all_variant_names        = [standalone_variant_names, amg_variant_names];
num_standalone           = numel(standalone_variant_names);
num_amg                  = numel(amg_variant_names);
num_all_variants         = numel(all_variant_names);

%% ======================== Kappa selection ================================
% High-contrast kappas designed to exploit NACA 0012 aerodynamic features.
kappa_names = { ...
    'wake_drift', ...
    'circulation_vortex', ...
    'pressure_side_switch', ...
};

all_kappas = define_kappa_list(params.dt);
all_names  = cellfun(@(k) k.name, all_kappas, 'UniformOutput', false);
kappas     = cell(numel(kappa_names), 1);
for i = 1:numel(kappa_names)
    idx = find(strcmp(all_names, kappa_names{i}), 1);
    if isempty(idx)
        error('Unknown kappa name "%s". Available: %s', ...
              kappa_names{i}, strjoin(all_names, ', '));
    end
    kappas{i} = all_kappas{idx};
end

%% ======================== Setup =========================================
results_root = fullfile(thisFileDir, 'benchmark_final');
if ~exist(results_root, 'dir'), mkdir(results_root); end

num_kap = numel(kappas);
Tmax    = params.Tstep * params.dt;
tgrid   = (1:params.Tstep-1) * params.dt;

% Save mesh plot
if params.visualize_mesh
    mesh_dir = fullfile(results_root, 'meshes');
    if ~exist(mesh_dir, 'dir'), mkdir(mesh_dir); end

    f = figure('Visible','off');
    triplot(msh.t, msh.p(:,1), msh.p(:,2), 'k');
    axis equal;
    title(sprintf('NACA 0012  (N=%d)', msh.N));
    exportgraphics(f, fullfile(mesh_dir, 'naca0012.png'), 'Resolution', 180);
    close(f);
end

%% ======================== Build cfg struct ===============================
cfg_base.mesh     = msh;
cfg_base.cn       = cn;
cfg_base.name     = 'naca0012';
cfg_base.cx       = cx;
cfg_base.cy       = cy;
cfg_base.sx       = sx;
cfg_base.sy       = sy;
cfg_base.sr       = sr;
cfg_base.fN       = fN;
cfg_base.neu_mask = neu_mask;

%% ======================== Kappa loop ====================================
all_stats = cell(num_kap, 1);

for k = 1:num_kap
    kname = kappas{k}.name;
    fprintf('\n========== Kappa %d/%d: %s ==========\n', k, num_kap, kname);

    cfg             = cfg_base;
    cfg.kappaFun    = kappas{k}.factory(cx, cy, sx, sy, sr, Tmax);
    cfg.kappa_name  = kname;
    cfg.kappa_label = kappas{k}.label;

    run_dir = fullfile(results_root, kname);
    if ~exist(run_dir, 'dir'), mkdir(run_dir); end

    all_stats{k} = solve_deflate_M_P(cfg, params, run_dir);

    for vi = 1:num_standalone
        vn = standalone_variant_names{vi};
        fprintf('  Done. Max [%s] = %d\n', vn, max(all_stats{k}.([vn '_solver_its'])));
    end
    for vi = 1:num_amg
        vn = amg_variant_names{vi};
        fprintf('  Done. Max [%s] = %d\n', vn, max(all_stats{k}.([vn '_solver_its'])));
    end
end

%% ======================== Write root CSV ================================
kappa_name_col    = {};
geometry_col      = {};
timestep_col      = [];
unprecond_its_col = [];
ichol_its_col     = [];
amg_its_col       = [];
chol_its_col      = [];
relres_col        = [];
flag_col          = [];
diffF_col         = [];

variant_its_cols = struct();
for vi = 1:num_all_variants
    variant_its_cols.(all_variant_names{vi}) = [];
end

for k = 1:num_kap
    st = all_stats{k};
    if isempty(st), continue; end
    n_steps           = numel(st.relres);
    kappa_name_col    = [kappa_name_col;    repmat({kappas{k}.name}, n_steps, 1)]; %#ok<AGROW>
    geometry_col      = [geometry_col;      repmat({'naca0012'},  n_steps, 1)]; %#ok<AGROW>
    timestep_col      = [timestep_col;      (1:n_steps)'];                         %#ok<AGROW>
    unprecond_its_col = [unprecond_its_col; st.unprecond_solver_its(:)];           %#ok<AGROW>
    ichol_its_col     = [ichol_its_col;     st.ichol_solver_its(:)];               %#ok<AGROW>
    amg_its_col       = [amg_its_col;       st.amg_precond_solver_its(:)];         %#ok<AGROW>
    chol_its_col      = [chol_its_col;      st.chol_solver_its(:)];                %#ok<AGROW>
    relres_col        = [relres_col;        st.relres(:)];                         %#ok<AGROW>
    flag_col          = [flag_col;          st.flags(:)];                          %#ok<AGROW>
    diffF_col         = [diffF_col;         st.ReldiffF(:)];                       %#ok<AGROW>
    for vi = 1:num_all_variants
        vn = all_variant_names{vi};
        variant_its_cols.(vn) = [variant_its_cols.(vn); st.([vn '_solver_its'])(:)]; %#ok<AGROW>
    end
end

T = table(kappa_name_col, geometry_col, timestep_col, ...
          unprecond_its_col, ichol_its_col, amg_its_col, chol_its_col, ...
          relres_col, flag_col, diffF_col, ...
          'VariableNames', {'kappa_name','geometry','timestep', ...
                            'unprecond_its','ichol_its','amg_its','chol_its', ...
                            'relres','flag','diffF'});
for vi = 1:num_all_variants
    vn = all_variant_names{vi};
    T.([vn '_its']) = variant_its_cols.(vn);
end
writetable(T, fullfile(results_root, 'all_results.csv'));
fprintf('\nSaved all_results.csv (%d rows)\n', height(T));

%% ======================== Summary plots =================================
summary_dir = fullfile(results_root, 'summary_plots');
if ~exist(summary_dir, 'dir'), mkdir(summary_dir); end

solver_fields = {'unprecond_solver_its','ichol_solver_its','amg_precond_solver_its','chol_solver_its'};
solver_labels = {'unprecond','ichol','amg-ichol','chol'};
base_styles   = {':','--',':','-.'};
for vi = 1:num_standalone
    vn = standalone_variant_names{vi};
    solver_fields{end+1} = [vn '_solver_its']; %#ok<AGROW>
    solver_labels{end+1} = strrep(vn, '_', ' '); %#ok<AGROW>
    base_styles{end+1}   = '-'; %#ok<AGROW>
end
for vi = 1:num_amg
    vn = amg_variant_names{vi};
    solver_fields{end+1} = [vn '_solver_its']; %#ok<AGROW>
    solver_labels{end+1} = strrep(vn, '_', ' '); %#ok<AGROW>
    base_styles{end+1}   = '--';                 %#ok<AGROW>
end
num_solvers = numel(solver_fields);
colors = lines(num_kap);

% All kappas on one plot
f = figure('Visible','off', 'Position', [100 100 900 500]);
hold on;
legs = {};
for k = 1:num_kap
    st = all_stats{k};
    if isempty(st), continue; end
    for s = 1:num_solvers
        plot(tgrid, st.(solver_fields{s}), base_styles{s}, ...
            'Color', colors(k,:), 'MarkerSize', 3);
        legs{end+1} = sprintf('%s %s', kappas{k}.label, solver_labels{s}); %#ok<AGROW>
    end
end
hold off; grid on;
xlabel('t_n'); ylabel('PCG iterations');
title(sprintf('NACA 0012  (sm=%d, ICHOL=%d, Deflat=%d)', ...
    params.sm_eig, params.ICHOL_PREC_REFRESH, params.DEFLAT_PREC_REFRESH));
legend(legs, 'Location', 'best', 'FontSize', 6);
exportgraphics(f, fullfile(summary_dir, 'all_kappas_comparison.png'), 'Resolution', 180);
close(f);

% Per-kappa plots
for k = 1:num_kap
    kname = kappas{k}.name;
    st = all_stats{k};
    if isempty(st), continue; end

    f = figure('Visible','off', 'Position', [100 100 900 500]);
    hold on;
    legs_k = {};
    for s = 1:num_solvers
        plot(tgrid, st.(solver_fields{s}), base_styles{s}, 'MarkerSize', 3);
        legs_k{end+1} = solver_labels{s}; %#ok<AGROW>
    end
    hold off; grid on;
    xlabel('t_n'); ylabel('PCG iterations');
    title(sprintf('NACA 0012 — %s', kappas{k}.label));
    legend(legs_k, 'Location', 'best', 'FontSize', 7);
    exportgraphics(f, fullfile(summary_dir, ['by_kappa_' kname '.png']), 'Resolution', 180);
    close(f);
end

%% ======================== Save run configuration ========================
run_cfg.params         = params;
run_cfg.geometry       = 'naca0012';
run_cfg.naca_hlead     = hlead;
run_cfg.naca_htrail    = htrail;
run_cfg.naca_hmax      = hmax;
run_cfg.naca_circx     = circx;
run_cfg.naca_circr     = circr;
run_cfg.kappa_names    = cellfun(@(k) k.name,  kappas, 'UniformOutput', false);
run_cfg.kappa_labels   = cellfun(@(k) k.label, kappas, 'UniformOutput', false);
run_cfg.standalone_variant_names = standalone_variant_names;
run_cfg.amg_variant_names        = amg_variant_names;
run_cfg.rng_seed       = 1;
run_cfg.matlab_version = version;
run_cfg.timestamp      = datestr(now, 'yyyy-mm-dd HH:MM:SS');
run_cfg.results_dir    = results_root;
run_cfg.mesh_info.name  = 'naca0012';
run_cfg.mesh_info.N     = msh.N;
run_cfg.mesh_info.numIN = msh.numIN;
run_cfg.mesh_info.numB  = msh.numB;

json_path = fullfile(results_root, 'run_config.json');
json_str  = jsonencode(run_cfg, 'PrettyPrint', true);
fid = fopen(json_path, 'w');
fwrite(fid, json_str);
fclose(fid);

save(fullfile(results_root, 'run_config.mat'), ...
     'params', 'kappas', 'cfg_base', 'standalone_variant_names', ...
     'amg_variant_names', 'hlead', 'htrail', 'hmax', 'circx', 'circr');

fprintf('Saved run_config.json and run_config.mat to %s\n', results_root);

%% ======================== Post-run analysis plots & CSVs ==============
hist_dir = fullfile(results_root, 'iteration_difference_hist');
if ~exist(hist_dir, 'dir'), mkdir(hist_dir); end

line_dir = fullfile(results_root, 'iteration_vs_timestep');
if ~exist(line_dir, 'dir'), mkdir(line_dir); end

% Auto-detect geometries and kappas from the table
geometries_post = unique(T.geometry);
kappa_list_post = unique(T.kappa_name);

% Speedup summary accumulator (built dynamically over all_variant_names × baselines)
baselines_post_for_cols = {'chol', 'ichol', 'amg'};
summary_cols = {'geometry', 'kappa'};
for bi = 1:numel(baselines_post_for_cols)
    for vi = 1:numel(all_variant_names)
        summary_cols{end+1} = sprintf('%s_vs_%s', all_variant_names{vi}, baselines_post_for_cols{bi}); %#ok<AGROW>
    end
end
for bi = 1:numel(baselines_post_for_cols)
    for vi = 1:numel(all_variant_names)
        summary_cols{end+1} = sprintf('%s_vs_%s_factor', all_variant_names{vi}, baselines_post_for_cols{bi}); %#ok<AGROW>
    end
end
summary_cols = [summary_cols, {'max_diff', 'max_factor', 'max_diff_method', 'max_factor_method'}];
summary_rows = {};

for i_post = 1:length(geometries_post)
    geo = geometries_post{i_post};

    for j_post = 1:length(kappa_list_post)
        kappa_post = kappa_list_post{j_post};

        mask = strcmp(T.kappa_name, kappa_post) & strcmp(T.geometry, geo);
        sub = T(mask, :);

        if isempty(sub)
            fprintf('No data for %s / %s — skipping.\n', geo, kappa_post);
            continue;
        end

        % --- Diffs (variants + baselines), built dynamically ---
        variant_diffs = struct();
        all_diffs_vec = [];
        for vi = 1:numel(all_variant_names)
            vn = all_variant_names{vi};
            d  = sub.chol_its - sub.([vn '_its']);
            variant_diffs.(vn) = d;
            all_diffs_vec = [all_diffs_vec; d]; %#ok<AGROW>
        end
        diff_ichol = sub.chol_its - sub.ichol_its;
        diff_amg   = sub.chol_its - sub.amg_its;
        all_diffs_vec = [all_diffs_vec; diff_ichol; diff_amg];

        % --- Iteration difference histogram ---
        fig = figure('Visible', 'off');
        edges_min = min(all_diffs_vec);
        edges_max = max(all_diffs_vec);
        edges = edges_min:1:edges_max+1;

        variant_hist_colors = {[0.2 0.4 0.8], [0.9 0.3 0.2], [0.2 0.7 0.3], [0.6 0.2 0.8], ...
                               [0.5 0.5 0.5], [0.3 0.3 0.9], [0.9 0.6 0.2]};
        legs_hist = {};
        hold on;
        for vi = 1:numel(all_variant_names)
            vn = all_variant_names{vi};
            cl = variant_hist_colors{min(vi, numel(variant_hist_colors))};
            histogram(variant_diffs.(vn), edges, 'FaceAlpha', 0.4, 'FaceColor', cl);
            legs_hist{end+1} = sprintf('chol - %s', strrep(vn, '_', '\_')); %#ok<AGROW>
        end
        histogram(diff_ichol, edges, 'FaceAlpha', 0.4, 'FaceColor', [0.8 0.6 0.1]);
        legs_hist{end+1} = 'chol - ichol';
        histogram(diff_amg, edges, 'FaceAlpha', 0.4, 'FaceColor', [0.1 0.6 0.6]);
        legs_hist{end+1} = 'chol - amg-ichol';
        hold off;

        legend(legs_hist, 'Location', 'best');
        xlabel('Iteration difference');
        ylabel('Count');
        title(sprintf('%s / %s', strrep(geo, '_', '\_'), strrep(kappa_post, '_', '\_')));

        fname = fullfile(hist_dir, sprintf('%s_%s.png', geo, kappa_post));
        saveas(fig, fname);
        close(fig);
        fprintf('Saved %s\n', fname);

        % --- Iterations vs timestep line plot ---
        sub = sortrows(sub, 'timestep');

        fig2 = figure('Visible', 'off');
        plot(sub.timestep, sub.chol_its,    '-o', 'Color', [0.2 0.4 0.8], 'MarkerSize', 3, 'LineWidth', 1);
        hold on;
        plot(sub.timestep, sub.ichol_its,   '-x', 'Color', [0.8 0.6 0.1], 'MarkerSize', 3, 'LineWidth', 1);
        plot(sub.timestep, sub.amg_its,     '-p', 'Color', [0.1 0.6 0.6], 'MarkerSize', 3, 'LineWidth', 1);

        variant_marker_chars = {'s', '^', 'd', 'v', '<', '>', 'h'};
        variant_line_colors  = {[0.9 0.3 0.2], [0.2 0.7 0.3], [0.6 0.2 0.8], [0.5 0.5 0.5], ...
                                [0.3 0.3 0.9], [0.9 0.6 0.2], [0.2 0.6 0.6]};
        legs_line = {'chol', 'ichol', 'amg-ichol'};
        for vi = 1:numel(standalone_variant_names)
            vn = standalone_variant_names{vi};
            mk = variant_marker_chars{min(vi, numel(variant_marker_chars))};
            cl = variant_line_colors{min(vi, numel(variant_line_colors))};
            plot(sub.timestep, sub.([vn '_its']), ['-' mk], 'Color', cl, 'MarkerSize', 3, 'LineWidth', 1);
            legs_line{end+1} = strrep(vn, '_', '\_'); %#ok<AGROW>
        end
        for vi = 1:numel(amg_variant_names)
            vn = amg_variant_names{vi};
            mk = variant_marker_chars{min(vi+num_standalone, numel(variant_marker_chars))};
            cl = variant_line_colors{min(vi+num_standalone, numel(variant_line_colors))};
            plot(sub.timestep, sub.([vn '_its']), ['--' mk], 'Color', cl, 'MarkerSize', 3, 'LineWidth', 1);
            legs_line{end+1} = strrep(vn, '_', '\_'); %#ok<AGROW>
        end
        hold off;

        legend(legs_line, 'Location', 'best');
        xlabel('Timestep');
        ylabel('PCG iterations');
        title(sprintf('%s / %s', strrep(geo, '_', '\_'), strrep(kappa_post, '_', '\_')));

        fname2 = fullfile(line_dir, sprintf('%s_%s.png', geo, kappa_post));
        saveas(fig2, fname2);
        close(fig2);
        fprintf('Saved %s\n', fname2);

        % --- Speedup summary computation ---
        rand_methods   = all_variant_names;
        baselines_post = {'chol', 'ichol', 'amg'};
        pair_names    = {};
        max_diffs     = [];
        factors_post  = [];

        for bi = 1:length(baselines_post)
            base_name = baselines_post{bi};
            base_its  = sub.([base_name '_its']);
            for ri = 1:length(rand_methods)
                rand_name = rand_methods{ri};
                rand_its  = sub.([rand_name '_its']);
                pair_names{end+1}   = [rand_name '_vs_' base_name]; %#ok<AGROW>
                max_diffs(end+1)    = max(base_its - rand_its); %#ok<AGROW>
                factors_post(end+1) = max(base_its ./ max(rand_its, 1)); %#ok<AGROW>
            end
        end

        [overall_max_diff,   md_idx] = max(max_diffs);
        [overall_max_factor, mf_idx] = max(factors_post);

        row = [{geo, kappa_post}, num2cell(max_diffs), num2cell(factors_post), ...
               {overall_max_diff, overall_max_factor, pair_names{md_idx}, pair_names{mf_idx}}];
        summary_rows{end+1} = row; %#ok<AGROW>
    end
end

% Write speedup summary CSV
if ~isempty(summary_rows)
    all_rows_summary = vertcat(summary_rows{:});
    summary_table = cell2table(all_rows_summary, 'VariableNames', summary_cols);
    csv_path = fullfile(results_root, 'speedup_summary.csv');
    writetable(summary_table, csv_path);
    fprintf('Wrote %s (%d rows)\n', csv_path, height(summary_table));
end

fprintf('\n========== All done. Results in: %s ==========\n', results_root);
