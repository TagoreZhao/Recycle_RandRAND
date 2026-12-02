function make_ablation_paper()
%MAKE_ABLATION_PAPER  Paper-legible mean-iters-vs-contrast plot.
%
%   Reads ablation_contrast/ablation_all_stats.mat and emits one vector
%   PDF into ablation_contrast/ablation_paper/. Styling matches
%   benchmark_final/make_iteration_vs_timestep_paper.m so this figure can
%   tile with the mesh-refine paper figures (4 in a row).
%
%   Usage:
%       cd report/ball_surface/ablation_contrast
%       make_ablation_paper

    here    = fileparts(mfilename('fullpath'));
    in_mat  = fullfile(here, 'ablation_all_stats.mat');
    out_dir = fullfile(here, 'ablation_paper');
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    S = load(in_mat);
    all_stats     = S.all_stats;
    contrast_vals = S.contrast_vals;
    num_c         = numel(contrast_vals);

    series = ablation_series_spec();

    means = zeros(num_c, numel(series));
    for ci = 1:num_c
        st = all_stats{ci};
        for si = 1:numel(series)
            means(ci, si) = mean(st.(series(si).col));
        end
    end

    fig = figure('Visible', 'off', 'Units', 'inches', ...
                 'Position', [0 0 5.0 3.2], 'Color', 'w');
    ax = axes(fig);
    hold(ax, 'on');

    legs = cell(1, numel(series));
    for si = 1:numel(series)
        s = series(si);
        plot(ax, contrast_vals, means(:, si), [s.style s.mark], ...
             'Color', s.color, 'MarkerSize', 5, 'LineWidth', 1.0);
        legs{si} = s.label;
    end
    hold(ax, 'off');

    set(ax, 'XScale', 'linear', 'YScale', 'linear', 'Box', 'on', ...
            'LineWidth', 0.75, 'FontSize', 12, 'FontWeight', 'bold', ...
            'XGrid', 'off', 'YGrid', 'off');
    ylim(ax, [0, max(1.25*max(means(:)), 10)]);

    xlabel(ax, '\kappa_{max} / \kappa_{min}', ...
           'FontSize', 13, 'FontWeight', 'bold');
    ylabel(ax, 'Mean PCG iterations', ...
           'FontSize', 13, 'FontWeight', 'bold');
    title(ax, 'ball\_surface / latitude\_banding / iters vs contrast', ...
          'FontSize', 13, 'FontWeight', 'bold');

    lgd = legend(ax, legs, 'Location', 'north', 'Box', 'off', ...
                 'FontSize', 10, 'FontWeight', 'bold', 'NumColumns', 2);
    lgd.ItemTokenSize = [14, 9];

    outfile = fullfile(out_dir, 'iters_vs_contrast.pdf');
    exportgraphics(fig, outfile, 'ContentType', 'vector');
    close(fig);
    fprintf('Wrote %s\n', outfile);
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
