function portfolio_report(model,t,cfg,out,ids)
%PORTFOLIO_REPORT Read saved solver artifacts and checkpoint matrix properties.
folder=fullfile(out,'report'); if ~isfolder(folder), mkdir(folder); end
registry=portfolio_methods(); fields=["residual_norm","relative_residual_norm", ...
    "normal_equation_residual_norm","relative_normal_equation_residual_norm","relative_residual_gap", ...
    "karlson_walden_backward_error_estimate","linear_system_normwise_backward_error", ...
    "normal_equation_normwise_backward_error","scaled_stationarity_residual", ...
    "relative_forward_error","relative_energy_norm_forward_error"];
summary=table; operator_summary=table; approximation=table;
for i=1:numel(t.operator_ids)
    operator_id=t.operator_ids(i); [op,local]=portfolio_operator_context(out,operator_id,cfg);
    path=fullfile(out,'operators',operator_id);
    sketch_file=fullfile(path,'sketches.mat');
    if isfile(sketch_file)
        sk=load(sketch_file,'sketch_key','matrix_id');
        assert(sk.matrix_id==operator_id&&isequaln(sk.sketch_key,portfolio_sketch_key(local)), ...
            'portfolio:StaleSketch','Rebuild construct after changing sketch settings.');
    end
    cost=src.benchmark.cost_report(path,local,registry.ids);
    writetable(cost,fullfile(path,'operator_cost_model.csv'));
    item=struct('operator_id',operator_id,'rho',op.rho,'mu',op.mu, ...
        'A_rows',op.A_size(1),'A_columns',op.A_size(2),'G_rows',op.G_size(1),'G_columns',op.G_size(2), ...
        'systems_using_operator',sum(t.history.operator_id==operator_id),'condition_G',NaN, ...
        'driver_factor_seconds',NaN,'reference_seconds',NaN,'native_construction_seconds',sum(cost.setup_seconds,'omitnan'), ...
        'shared_sketch_seconds',0,'diagnostic_seconds',0,'spectrum_seconds',0,'matrix_property_seconds',0);
    spectra=table((1:op.G_size(2))','VariableNames',{'index'});
    file=fullfile(path,'driver_factors.mat');
    if isfile(file), saved=load(file,'factors'); item.driver_factor_seconds=saved.factors.seconds; end
    file=fullfile(path,'reference','factors.mat');
    if isfile(file)
        saved=load(file,'reference'); item.condition_G=saved.reference.condition; item.reference_seconds=saved.reference.seconds;
        writetable(table((1:op.G_size(2))',saved.reference.sigma_G,'VariableNames',{'index','sigma_G'}),fullfile(path,'reference','spectrum.csv'));
    end
    file=fullfile(path,'sketches.mat');
    if isfile(file), saved=load(file,'shared_construction_cost'); item.shared_sketch_seconds=sum(saved.shared_construction_cost.seconds); end
    for method=registry.ids
        file=fullfile(path,'diagnostics',method+".mat");
        construction_file=fullfile(path,'constructions',method+".mat");
        if isfile(construction_file)
            construction=load(construction_file,'construction');
            expected=src.benchmark.construction_key(local,method,operator_id,construction.construction.key.sketch_id);
            assert(isequaln(construction.construction.key,expected),'portfolio:StaleConstruction', ...
                'Rebuild %s construction after changing numerical settings.',method);
        end
        if isfile(file)
            saved=load(file,'diagnostic'); d=saved.diagnostic;
            a=struct('operator_id',operator_id,'method',method,'error',d.error);
            for name=["range_error","deflation_error","projector_error","adjoint_error","diagnostic_seconds"]
                a.(name)=d.(name);
            end
            item.diagnostic_seconds=item.diagnostic_seconds+d.diagnostic_seconds;
            approximation=[approximation;struct2table(a)]; %#ok<AGROW>
        end
        file=fullfile(path,'diagnostics',method+"_spectrum.mat");
        if isfile(file)
            saved=load(file,'spectrum'); item.spectrum_seconds=item.spectrum_seconds+saved.spectrum.seconds;
            spectra.(method)=saved.spectrum.singular_values_GP.^2;
        end
    end
    if width(spectra)>1
        writetable(spectra,fullfile(path,'diagnostics','normal_spectra.csv'));
        if cfg.plots
            fig=figure('Visible','off','Color','w'); ax=axes(fig); ax.YScale='log'; hold(ax,'on'); grid(ax,'on'); labels=strings(0,1);
            for j=1:numel(registry.ids)
                method=registry.ids(j); if ~ismember(method,string(spectra.Properties.VariableNames)), continue; end
                semilogy(ax,spectra.index,spectra.(method),'Color',cfg.plot_method_colors(j,:),'LineWidth',cfg.plot_line_width);
                labels(end+1,1)=registry.labels(j); %#ok<AGROW>
            end
            xline(ax,cfg.l,':','sketch rank'); yline(ax,op.mu,':','original LS mu');
            xlabel(ax,'Descending eigenvalue index'); ylabel(ax,'Squared singular value of G P'); legend(ax,labels,'Location','northeast');
            exportgraphics(fig,fullfile(path,'diagnostics','normal_spectra.png'),'Resolution',cfg.plot_resolution);
            exportgraphics(fig,fullfile(path,'diagnostics','normal_spectra.pdf'),'ContentType','vector'); close(fig);
        end
    end
    plot_data=portfolio_operator_plots(op,local,path);
    item.matrix_property_seconds=plot_data.properties.seconds;
    operator_summary=[operator_summary;struct2table(item)]; %#ok<AGROW>
    index_file=fullfile(path,'README.md'); fid=fopen(index_file,'w'); clean=onCleanup(@() fclose(fid));
    fprintf(fid,'# Shared ADMM operator\n\nRho %.17g; LS mu %.17g. A: %d x %d; G: %d x %d.\n\n',op.rho,op.mu,op.A_size,op.G_size);
    fprintf(fid,'[Specification](specification.mat) | [Native setup costs](operator_cost_model.csv) | [Reference](reference/factors.mat)\n\n');
    fprintf(fid,'[Matrix properties](matrix/README.md) | [Approximation properties](approximation/README.md) | [Numerical plot data](plot_data.mat) | [Plot formulas](plot_formulas.csv)\n\n');
    if width(spectra)>1
        fprintf(fid,'[Normal spectra CSV](diagnostics/normal_spectra.csv)');
        if isfile(fullfile(path,'diagnostics','normal_spectra.png'))
            fprintf(fid,' | [Normal spectra PNG](diagnostics/normal_spectra.png) | [PDF](diagnostics/normal_spectra.pdf)');
        end
        fprintf(fid,'\n\n');
    end
    fprintf(fid,'Constructions and operator-only diagnostics are shared by all systems referencing this operator.\n'); clear clean
end
system_summary=t.history; system_summary.Properties.VariableNames{1}='system_id';
system_summary.selected=ismember(system_summary.system_id,ids);
system_summary.replay_status=repmat("unselected",height(system_summary),1);
for id=ids
    replay=fullfile(out,'replays',sprintf('system_%06d',id)); rows=table; histories=cell(1,numel(registry.ids));
    for j=1:numel(registry.ids)
        method=registry.ids(j); s=struct('system_id',id,'operator_id',t.history.operator_id(id), ...
            'method',method,'label',registry.labels(j),'family',registry.families(j),'group',registry.groups(j), ...
            'requested',ismember(method,cfg.methods),'status',"not_constructed",'iterations',0,'restarts',0, ...
            'target_reached',false,'solve_seconds',NaN,'metric_seconds',NaN,'wall_seconds',NaN, ...
            'saddle_relative_residual',NaN,'error',"");
        for name=fields, s.(name)=NaN; end
        shared=fullfile(out,'operators',s.operator_id,'constructions',method+".mat");
        if isfile(shared)
            saved=load(shared,'construction'); s.status="constructed";
            if strlength(saved.construction.error)>0, s.status="construction_failed"; s.error=saved.construction.error; end
        end
        file=fullfile(replay,'solves',method+".mat");
        if isfile(file)
            saved=load(file,'row'); r=saved.row;
            assert(r.operator_id==s.operator_id,'portfolio:StaleSolve','Replay operator mismatch.');
            for name=["status","iterations","restarts","target_reached","solve_seconds","metric_seconds", ...
                    "wall_seconds","saddle_relative_residual","error"]
                s.(name)=r.(name);
            end
            histories{j}=r.history;
            if ~isempty(r.history), for name=fields, s.(name)=r.history.(name)(end); end; end
        end
        rows=[rows;struct2table(s)]; %#ok<AGROW>
    end
    summary=[summary;rows]; %#ok<AGROW>
    requested=rows(rows.requested,:);
    if all(ismember(requested.status,["converged","iteration_limit","residual_target_not_met","stagnated","breakdown","preconditioner_failure"]))
        system_summary.replay_status(id)="completed";
    elseif any(requested.status=="failed"|requested.status=="construction_failed")
        system_summary.replay_status(id)="failed";
    else, system_summary.replay_status(id)="pending"; end
    if ~isfolder(replay), mkdir(replay); end
    writetable(rows,fullfile(replay,'summary.csv'));
    fid=fopen(fullfile(replay,'README.md'),'w'); clean=onCleanup(@() fclose(fid));
    fprintf(fid,'# Captured system %d\n\n[Summary](summary.csv) | [Independent reference](reference.mat) | [Shared operator](../../operators/%s/README.md)\n\n',id,t.history.operator_id(id));
    fprintf(fid,'LS unknowns are multipliers. These replay solutions never advance the captured ADMM trajectory.\n'); clear clean
    if cfg.plots&&any(~cellfun(@isempty,histories))
        portfolio_metric_plots(cfg,replay,id,registry,fields,histories);
    end
end
writetable(summary,fullfile(folder,'summary.csv')); writetable(operator_summary,fullfile(folder,'operators.csv'));
writetable(system_summary,fullfile(folder,'systems.csv')); writetable(approximation,fullfile(folder,'approximation_metrics.csv'));
v=t.scaled.variable_scale.*t.state.v; w=v(1:model.asset_count);
weights=table(model.symbols,model.source_column_indices,w,'VariableNames',{'symbol','source_column','weight'});
writetable(weights,fullfile(folder,'portfolio_weights.csv'));
variance=norm(model.F'*w)^2+sum(model.asset_variance.*w.^2);
portfolio=table(string(t.status),abs(sum(w)-1),min(w),max(w),variance,model.means'*w, ...
    variance-model.means'*w/model.gamma,'VariableNames', ...
    {'status','budget_error','minimum_weight','maximum_weight','variance','expected_return','objective'});
writetable(portfolio,fullfile(folder,'portfolio_summary.csv'));
portfolio_weights_plot(weights,portfolio,cfg,folder);
portfolio_replay_plots(out,t);
report=struct('model_id',model.id,'trajectory_id',t.id,'configuration',cfg,'summary',summary, ...
    'operators',operator_summary,'systems',system_summary,'portfolio',portfolio,'weights',weights);
portfolio_save(fullfile(folder,'report.mat'),struct('report',report));
json_settings=cfg; json_settings.max_restarts=string(cfg.max_restarts);
fid=fopen(fullfile(out,'settings.json'),'w'); clean=onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(json_settings,PrettyPrint=true)); clear clean
fid=fopen(fullfile(folder,'README.md'),'w'); clean=onCleanup(@() fclose(fid));
fprintf(fid,'# OSQP portfolio ADMM capture and replay\n\n');
fprintf(fid,'%d assets, %d factors, %d observed training rows. Each G is %d x %d.\n\n', ...
    model.asset_count,model.factor_count,model.sample_count,model.dimensions.G);
fprintf(fid,'Dataset: Huge Stock Market. Observed daily close-to-close simple returns, %s through %s.\n\n', ...
    model.retained_dates(1),model.retained_dates(end));
fprintf(fid,'Stocks are ranked by valid training counts with lexicographic symbol ties. Complete rows use %d of %d prepared training dates; retained source IDs have %d gaps. No test returns are fitted.\n\n', ...
    model.sample_count,model.training_rows,model.source_id_gaps);
fprintf(fid,'Captured %d systems and %d distinct operators; trajectory status: %s. Selected %d systems for replay.\n\n', ...
    t.iteration,numel(t.operator_ids),t.status,numel(ids));
fprintf(fid,'[Systems](systems.csv) | [Operators](operators.csv) | [Replay summary](summary.csv) | [Weights](portfolio_weights.csv) | [Objective](portfolio_summary.csv)\n\n');
fprintf(fid,'[Browse each system with matrix, approximation and solver plots together](../replays/README.md).\n\n');
fprintf(fid,'Each distinct operator has its own matrix and approximation collection, shared by all its RHS records:\n\n');
fprintf(fid,'| Operator | Rho | Matrix properties | Approximation properties |\n|---|---:|---|---|\n');
for i=1:height(operator_summary)
    id=operator_summary.operator_id(i);
    fprintf(fid,'| [%s](../operators/%s/README.md) | %.6g | [Matrix](../operators/%s/matrix/README.md) | [Approximation](../operators/%s/approximation/README.md) |\n', ...
        extractBefore(id,13),id,operator_summary.rho(i),id,id);
end
fprintf(fid,'\n');
if isfile(fullfile(folder,'portfolio_weights.png'))
    fprintf(fid,'[<img src="portfolio_weights.png" width="700">](portfolio_weights.png)\n\n[Portfolio weights PNG](portfolio_weights.png) | [PDF](portfolio_weights.pdf). Weights are the final captured ADMM iterate, with feasibility violations left visible.\n\n');
end
fprintf(fid,'%d replay records met both LS accuracy targets; %d reached the configured iteration cap. Captured ADMM convergence is separate from these replay statuses.\n\n', ...
    sum(summary.target_reached),sum(summary.status=="iteration_limit"));
if isfile(fullfile(out,'replays','system_000001','metrics','karlson_walden_backward_error_estimate.png'))
    fprintf(fid,'[Example system-1 KW convergence](../replays/system_000001/metrics/karlson_walden_backward_error_estimate.png). Every selected system has full numerical histories; PNG/PDF generation can be requested separately with plots=true.\n\n');
end
fprintf(fid,'Shared driver factorization %.6gs; core trajectory solves %.6gs. Replay solve %.6gs; replay metrics %.6gs.\n\n', ...
    t.factorization_seconds_total,t.solve_seconds_total,sum(summary.solve_seconds,'omitnan'),sum(summary.metric_seconds,'omitnan'));
fprintf(fid,'Financial model: [OSQP Appendix A.4, Eq. 37](https://arxiv.org/pdf/1711.08013). Optimizer: Algorithm 1 and section 5.2 of the same paper. No financial ridge is added.\n\n');
fprintf(fid,'The risk estimator uses training-only centered PCA and diagonal residual variance. Dimensions, horizon and missingness are benchmark adaptations. Replay measures inner solves, not end-to-end optimization speedups or investment performance.\n');
clear clean
fid=fopen(fullfile(out,'README.md'),'w'); clean=onCleanup(@() fclose(fid));
fprintf(fid,'# OSQP portfolio ADMM benchmark\n\n%d stocks, %d factors; %d captured systems, %d distinct operators; each augmented LS matrix is %d x %d.\n\n', ...
    model.asset_count,model.factor_count,t.iteration,numel(t.operator_ids),model.dimensions.G);
fprintf(fid,'[Complete report](report/README.md) | [Settings](settings.json) | [Captured systems](systems/manifest.csv) | [ADMM history](trajectory/history.csv) | [Verification](verification.json) | [Source provenance](source_provenance.json)\n\n');
fprintf(fid,'[Inspect all plots by system replay](replays/README.md). Each existing replays/system_XXXXXX folder contains matrix/, approximation/ and metrics/.\n\n');
fprintf(fid,'Matrix and approximation properties are saved once per operator; convergence metrics are saved per selected RHS.\n\n');
fprintf(fid,'| Operator | Rho | Matrix | Approximation |\n|---|---:|---|---|\n');
for i=1:height(operator_summary)
    id=operator_summary.operator_id(i);
    fprintf(fid,'| [%s](operators/%s/README.md) | %.6g | [Matrix](operators/%s/matrix/README.md) | [Approximation](operators/%s/approximation/README.md) |\n', ...
        extractBefore(id,13),id,operator_summary.rho(i),id,id);
end
fprintf(fid,'\nThe financial model is [OSQP Appendix A.4, Eq. 37](https://arxiv.org/pdf/1711.08013). The captured optimizer uses OSQP Algorithm 1 and its adaptive penalty updates.\n');
clear clean
verification=portfolio_verify(model,t,cfg,out,ids);
provenance=portfolio_source_provenance();
fid=fopen(fullfile(out,'source_provenance.json'),'w'); clean=onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(provenance,PrettyPrint=true)); clear clean
verification.source_provenance_id=provenance.implementation_id;
fid=fopen(fullfile(out,'verification.json'),'w'); clean=onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(verification,PrettyPrint=true));
end
