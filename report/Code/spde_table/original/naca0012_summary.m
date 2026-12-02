function make_paper_summary_table()
%MAKE_PAPER_SUMMARY_TABLE  Per-(geometry,kappa) paper summary from all_results.csv.
    here = fileparts(mfilename('fullpath'));
    in_csv  = fullfile(here, 'benchmark_final', 'all_results.csv');
    out_csv = fullfile(here, 'benchmark_final', 'paper_summary_table.csv');

    T = readtable(in_csv);
    [G, geom, kappa] = findgroups(T.geometry, T.kappa_name);

    agg = @(v, fn) splitapply(fn, v, G);
    our = T.two_level_sketch_tent_chebychev_its;

    mean_amg   = agg(T.amg_its,   @mean);
    mean_ich   = agg(T.ichol_its, @mean);
    mean_chol  = agg(T.chol_its,  @mean);
    mean_our   = agg(our,         @mean);
    std_amg    = agg(T.amg_its,   @(v) std(v, 1));
    std_ich    = agg(T.ichol_its, @(v) std(v, 1));
    std_chol   = agg(T.chol_its,  @(v) std(v, 1));
    std_our    = agg(our,         @(v) std(v, 1));
    max_amg_f  = splitapply(@(b, o) max(b ./ o), T.amg_its,   our, G);
    max_ich_f  = splitapply(@(b, o) max(b ./ o), T.ichol_its, our, G);
    max_chol_f = splitapply(@(b, o) max(b ./ o), T.chol_its,  our, G);

    out = table(geom, kappa, mean_amg, mean_ich, mean_chol, mean_our, ...
                std_amg, std_ich, std_chol, std_our, ...
                max_amg_f, max_ich_f, max_chol_f, ...
        'VariableNames', {'Geometry', 'Kappafunction', ...
            'mean # AMG', 'mean # Ichol', 'mean # chol', 'mean # our', ...
            'std # AMG', 'std # Ichol', 'std # chol', 'std # our', ...
            'max AMG factor', 'max ichol factor', 'max chol factor'});

    writetable(out, out_csv);
    fprintf('Wrote %s (%d rows)\n', out_csv, height(out));
end
