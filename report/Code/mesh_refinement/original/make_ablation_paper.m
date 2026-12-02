function make_ablation_paper()
%MAKE_ABLATION_PAPER  Paper-legible mesh-refine ablation plots.
%
%   Reads ablation_mesh_refine/ablation_all_stats.mat and emits THREE
%   vector PDFs into ablation_mesh_refine/ablation_paper/:
%     - iters_vs_h0.pdf          mean iters vs h0  (semilog x, reversed)
%     - coarsest_h0_0.15.pdf     per-timestep iters at coarsest mesh
%     - finest_h0_0.035.pdf      per-timestep iters at finest mesh
%
%   The 2-panel ablation_coarse_vs_fine.png is intentionally split into
%   two single-panel PDFs so all four ablation paper figures (contrast +
%   h0 + coarsest + finest) can tile 4-in-a-row with identical styling
%   matched to benchmark_final/make_iteration_vs_timestep_paper.m.
%
%   Usage:
%       cd report/ball_surface/ablation_mesh_refine
%       make_ablation_paper

    here    = fileparts(mfilename('fullpath'));
    in_mat  = fullfile(here, 'ablation_all_stats.mat');
    out_dir = fullfile(here, 'ablation_paper');
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    S = load(in_mat);
    all_stats = S.all_stats;
    h0_vals   = S.h0_vals;
    dt        = S.params.dt;
    num_h     = numel(h0_vals);

    series = ablation_series_spec();

    %------------------------------------------------------------------
    % Plot B: mean iters vs h0 (semilog x, reversed)
    %------------------------------------------------------------------
    means = zeros(num_h, numel(series));
    for hi = 1:num_h
        st = all_stats{hi};
        for si = 1:numel(series)
            means(hi, si) = mean(st.(series(si).col));
        end
    end

    fig = figure('Visible', 'off', 'Units', 'inches', ...
                 'Position', [0 0 5.0 3.2], 'Color', 'w');
    ax = axes(fig);
    hold(ax, 'on');
    legs = cell(1, numel(series));
    for si = 1:numel(series)
        s = series(si);
        plot(ax, h0_vals, means(:, si), [s.style s.mark], ...
             'Color', s.color, 'MarkerSize', 5, 'LineWidth', 1.0);
        legs{si} = s.label;
    end
    hold(ax, 'off');
    set(ax, 'XScale', 'linear', 'YScale', 'linear', 'XDir', 'reverse', ...
            'Box', 'on', 'LineWidth', 0.75, ...
            'FontSize', 12, 'FontWeight', 'bold', ...
            'XGrid', 'off', 'YGrid', 'off');
    ylim(ax, [0, max(1.25*max(means(:)), 10)]);
    xlabel(ax, 'h_0  (mesh edge length)', ...
           'FontSize', 13, 'FontWeight', 'bold');
    ylabel(ax, 'Mean PCG iterations', ...
           'FontSize', 13, 'FontWeight', 'bold');
    title(ax, 'ball\_surface / latitude\_banding / iters vs h_0', ...
          'FontSize', 13, 'FontWeight', 'bold');
    lgd = legend(ax, legs, 'Location', 'north', 'Box', 'off', ...
                 'FontSize', 10, 'FontWeight', 'bold', 'NumColumns', 2);
    lgd.ItemTokenSize = [14, 9];
    outfile = fullfile(out_dir, 'iters_vs_h0.pdf');
    exportgraphics(fig, outfile, 'ContentType', 'vector');
    close(fig);
    fprintf('Wrote %s\n', outfile);

    %------------------------------------------------------------------
    % Plots C and D: per-timestep iters at coarsest and finest mesh
    %------------------------------------------------------------------
    panels = struct( ...
        'idx',     {1, num_h}, ...
        'tag',     {'coarsest', 'finest'}, ...
        'h0_str',  {sprintf('%.2f', h0_vals(1)), sprintf('%.3f', h0_vals(end))});

    for pi_ = 1:numel(panels)
        p  = panels(pi_);
        st = all_stats{p.idx};
        n_t   = numel(st.chol_solver_its);
        tgrid = (1:n_t) * dt;

        fig = figure('Visible', 'off', 'Units', 'inches', ...
                     'Position', [0 0 5.0 3.2], 'Color', 'w');
        ax = axes(fig);
        hold(ax, 'on');
        legs = cell(1, numel(series));
        for si = 1:numel(series)
            s = series(si);
            plot(ax, tgrid, st.(s.col), [s.style s.mark], ...
                 'Color', s.color, 'MarkerSize', 2.5, 'LineWidth', 0.6);
            legs{si} = s.label;
        end
        hold(ax, 'off');
        set(ax, 'YScale', 'linear', 'Box', 'on', 'LineWidth', 0.75, ...
                'FontSize', 12, 'FontWeight', 'bold', ...
                'XGrid', 'off', 'YGrid', 'off');
        ymax_all = 0;
        for sj = 1:numel(series)
            ymax_all = max(ymax_all, max(st.(series(sj).col)));
        end
        ylim(ax, [0, max(1.25*ymax_all, 10)]);
        xlabel(ax, 'Timestep', 'FontSize', 13, 'FontWeight', 'bold');
        ylabel(ax, 'PCG iterations', 'FontSize', 13, 'FontWeight', 'bold');
        title(ax, sprintf('ball\\_surface / latitude\\_banding / h_0 = %s', p.h0_str), ...
              'FontSize', 13, 'FontWeight', 'bold');
        lgd = legend(ax, legs, 'Location', 'north', 'Box', 'off', ...
                     'FontSize', 10, 'FontWeight', 'bold', 'NumColumns', 2);
        lgd.ItemTokenSize = [14, 9];
        outfile = fullfile(out_dir, sprintf('%s_h0_%s.pdf', p.tag, p.h0_str));
        exportgraphics(fig, outfile, 'ContentType', 'vector');
        close(fig);
        fprintf('Wrote %s\n', outfile);
    end
end


function series = ablation_series_spec()
%ABLATION_SERIES_SPEC  Shared 4-solver visual scheme (matches benchmark paper).
    series = struct( ...
        'col',   {'chol_solver_its', 'ichol_solver_its', ...
                  'amg_precond_solver_its', ...
                  'two_level_sketch_tent_chebychev_solver_its'}, ...
        'label', {'chol', 'ichol', 'amg-ichol', ...
                  'two\_level\_sketch\_tent\_chebychev'}, ...
        'style', {'-', '-', '-', '-'}, ...
        'mark',  {'o', 'x', 'p', '^'}, ...
        'color', {[0.20 0.40 0.80], [0.80 0.60 0.10], ...
                  [0.10 0.60 0.60], [0.20 0.70 0.30]});
end
