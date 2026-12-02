function make_ablation_paper()
%MAKE_ABLATION_PAPER  Paper-legible duration ablation plot.
%
%   Reads ablation_duration/ablation_all_stats.mat (single Tstep run)
%   and emits one vector PDF into ablation_duration/ablation_paper/:
%     - iters_vs_timestep.pdf   PCG iters vs timestep index at Tstep_vals(end)
%
%   Styling matches ablation_contrast/ and ablation_mesh_refine/ so
%   the ablation figures tile in the paper with identical look.
%
%   Usage:
%       cd report/ball_surface/ablation_duration
%       make_ablation_paper

    here    = fileparts(mfilename('fullpath'));
    in_mat  = fullfile(here, 'ablation_all_stats.mat');
    out_dir = fullfile(here, 'ablation_paper');
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    S = load(in_mat);
    all_stats  = S.all_stats;
    Tstep_vals = S.Tstep_vals;

    series = ablation_series_spec();

    T  = Tstep_vals(end);
    st = all_stats{end};
    n_t   = numel(st.chol_solver_its);
    xgrid = 1:n_t;

    fig = figure('Visible', 'off', 'Units', 'inches', ...
                 'Position', [0 0 5.0 3.2], 'Color', 'w');
    ax = axes(fig);
    hold(ax, 'on');
    legs = cell(1, numel(series));
    for si = 1:numel(series)
        s = series(si);
        plot(ax, xgrid, st.(s.col), [s.style s.mark], ...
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
    title(ax, sprintf('ball\\_surface / latitude\\_banding / T_{step} = %d', T), ...
          'FontSize', 13, 'FontWeight', 'bold');
    lgd = legend(ax, legs, 'Location', 'north', 'Box', 'off', ...
                 'FontSize', 10, 'FontWeight', 'bold', 'NumColumns', 2);
    lgd.ItemTokenSize = [14, 9];

    outfile = fullfile(out_dir, 'iters_vs_timestep.pdf');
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
