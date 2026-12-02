function make_iteration_vs_timestep_paper()
%MAKE_ITERATION_VS_TIMESTEP_PAPER  Paper-legible per-kappa iteration plots.
%
%   Reads benchmark_final/all_results.csv and emits one vector PDF per kappa
%   function into benchmark_final/iteration_vs_timestep_paper/. Each figure
%   plots PCG iteration count vs. timestep for the 8 solver variants tracked
%   in all_results.csv, formatted for inclusion in a paper:
%     - compact figure size (5.0 x 3.2 in)
%     - small axis/label/legend fonts (9/10/8 pt)
%     - thin axes (0.75 pt), no grid
%     - bold title "<geometry> / <kappa>" reading geometry from the CSV
%     - log y-axis so chol peaks (~700) and deflation cluster (~10-50)
%       both remain visible
%     - frameless 2-column legend placed inside the axes at 'south' — the
%       log-y range below ~10 is empty of data, so the legend cannot
%       overlap any line
%
%   The existing PNGs in iteration_vs_timestep/ are not touched.
%
%   Usage:
%       cd report/ball_surface/benchmark_final
%       make_iteration_vs_timestep_paper

    here    = fileparts(mfilename('fullpath'));
    in_csv  = fullfile(here, 'all_results.csv');
    out_dir = fullfile(here, 'iteration_vs_timestep_paper');
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    T = readtable(in_csv);

    % Order of series (matches run_benchmark.m colors/markers).
    series = struct( ...
        'col',   {'chol_its', 'ichol_its', 'amg_its', ...
                  'two_level_exact_its', ...
                  'two_level_sketch_tent_chebychev_its', ...
                  'two_level_amg_exact_its', ...
                  'two_level_amg_gaussian_its', ...
                  'two_level_amg_sjlt_its'}, ...
        'label', {'chol', 'ichol', 'amg-ichol', ...
                  'two\_level\_exact', ...
                  'two\_level\_sketch\_tent\_chebychev', ...
                  'two\_level\_amg\_exact', ...
                  'two\_level\_amg\_gaussian', ...
                  'two\_level\_amg\_sjlt'}, ...
        'style', {'-', '-', '-', '-', '-', '--', '--', '--'}, ...
        'mark',  {'o', 'x', 'p', 's', '^', 'd', 'v', '<'}, ...
        'color', {[0.20 0.40 0.80], [0.80 0.60 0.10], [0.10 0.60 0.60], ...
                  [0.90 0.30 0.20], [0.20 0.70 0.30], ...
                  [0.60 0.20 0.80], [0.50 0.50 0.50], [0.30 0.30 0.90]});

    kappas = unique(T.kappa_name, 'stable');

    for ki = 1:numel(kappas)
        kappa = kappas{ki};
        sub   = sortrows(T(strcmp(T.kappa_name, kappa), :), 'timestep');

        fig = figure('Visible', 'off', 'Units', 'inches', ...
                     'Position', [0 0 5.0 3.2], 'Color', 'w');
        ax = axes(fig);
        hold(ax, 'on');

        legs = cell(1, numel(series));
        for si = 1:numel(series)
            s = series(si);
            plot(ax, sub.timestep, sub.(s.col), [s.style s.mark], ...
                 'Color', s.color, 'MarkerSize', 2.5, 'LineWidth', 0.6);
            legs{si} = s.label;
        end
        hold(ax, 'off');

        set(ax, 'YScale', 'log', 'Box', 'on', 'LineWidth', 0.75, ...
                'FontSize', 12, 'FontWeight', 'bold', ...
                'XGrid', 'off', 'YGrid', 'off');
        ylim(ax, [1, max(1.5*max(sub.chol_its), 10)]);

        xlabel(ax, 'Timestep', 'FontSize', 13, 'FontWeight', 'bold');
        ylabel(ax, 'PCG iterations (log scale)', 'FontSize', 13, 'FontWeight', 'bold');
        geom = sub.geometry{1};
        title(ax, sprintf('%s / %s', ...
                  strrep(geom,  '_', '\_'), ...
                  strrep(kappa, '_', '\_')), ...
              'FontSize', 13, 'FontWeight', 'bold');

        lgd = legend(ax, legs, 'Location', 'south', 'Box', 'off', ...
                     'FontSize', 10, 'FontWeight', 'bold', 'NumColumns', 2);
        lgd.ItemTokenSize = [14, 9];

        outfile = fullfile(out_dir, sprintf('ball_surface_%s.pdf', kappa));
        exportgraphics(fig, outfile, 'ContentType', 'vector');
        close(fig);
        fprintf('Wrote %s\n', outfile);
    end
end
