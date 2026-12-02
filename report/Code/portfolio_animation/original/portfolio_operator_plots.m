function data=portfolio_operator_plots(op,cfg,out,plot_files)
%PORTFOLIO_OPERATOR_PLOTS Restore the historical matrix/approximation collection.
% Read saved method diagnostics/spectra; never construct or replay a solver.
registry=portfolio_methods(); p=portfolio_matrix_properties(op,cfg,out);
matrix=fullfile(out,'matrix'); approximation=fullfile(out,'approximation');
if ~isfolder(approximation), mkdir(approximation); end
spectra=table((1:op.G_size(2))','VariableNames',{'index'}); measurements=table;
inputs=struct('method',{},'construction_id',{},'spectrum_key',{});
reference_id=""; file=fullfile(out,'reference','factors.mat');
if isfile(file)
    saved=load(file,'reference'); assert(saved.reference.operator_id==op.id,'portfolio:StaleReference','Operator mismatch.');
    reference_id=saved.reference.id;
end
for method=registry.ids
    file=fullfile(out,'constructions',method+".mat"); construction_id="";
    if isfile(file), saved=load(file,'construction'); construction_id=saved.construction.id; end
    item=struct('method',method,'construction_id',construction_id,'spectrum_key',struct);
    file=fullfile(out,'diagnostics',method+".mat");
    if isfile(file)
        saved=load(file,'diagnostic'); d=saved.diagnostic;
        expected=struct('tolerance',cfg.diagnostic_tolerance,'max_iterations',cfg.diagnostic_max_iterations);
        assert(d.construction_id==construction_id&&isequaln(d.key,expected), ...
            'portfolio:StaleDiagnostic','Refresh %s diagnostics before plotting.',method);
        row=struct('operator_id',op.id,'method',method,'kind',d.kind,'error',d.error);
        for name=["deflation_error","deflation_flag","projector_error","projector_flag","range_error","range_flag"]
            row.(name)=d.(name);
        end
        measurements=[measurements;struct2table(row)]; %#ok<AGROW>
    end
    file=fullfile(out,'diagnostics',method+"_spectrum.mat");
    if isfile(file)
        saved=load(file,'spectrum'); s=saved.spectrum;
        expected=struct('matrix_id',op.id,'construction_id',construction_id,'reference_id',reference_id);
        assert(isequaln(s.key,expected),'portfolio:StaleSpectrum','Refresh %s spectrum before plotting.',method);
        spectra.(method)=s.singular_values_GP;
        item.spectrum_key=s.key;
    end
    inputs(end+1)=item; %#ok<AGROW>
end
matrix_names=["singular_spectrum","normal_spectrum","geometry","deflation_reference","ridge_filter"];
approximation_names=["deflation_error","projector_error","range_error","preconditioned_spectra"];
all_plots=["matrix/"+matrix_names,"approximation/"+approximation_names];
if nargin<4, plot_files=all_plots; end
assert(all(ismember(string(plot_files),all_plots)),'portfolio:PlotSelection','Unknown operator plot.');
matrix_formulas=["$\sigma_i(A)$ (min(m,n) singular values)", ...
    "$\lambda_i(G^\top G)=\sigma_i(A)^2+\mu$, including the right nullspace", ...
    "Row norms; $(m/r)\operatorname{diag}(U_rU_r^\top)$; column cosine similarity; $(n/j)\operatorname{diag}(V_jV_j^\top)$", ...
    "$\|A-A_k\|_2=\sigma_{k+1}(A)$ and $\|A-A_k\|_F=(\sum_{i>k}\sigma_i(A)^2)^{1/2}$", ...
    "$f_i=\sigma_i(A)^2/(\sigma_i(A)^2+\mu)$, with zero filter in the structural right nullspace"];
equations=[ ...
    "$\|(I-Q_VQ_V^\top)G(I-Q_UQ_U^\top)\|_2$", "$\|G(I-Q_UQ_U^\top)\|_2$"; ...
    "$\max\{\|\Pi_U-Q_UQ_U^\top\|_2,\|\Pi_V-Q_VQ_V^\top\|_2\}$", "$\|\Pi_U-Q_UQ_U^\top\|_2$"; ...
    "$\|(I-Q_VQ_V^\top)G\|_2$", "$\|(I-Q_UQ_U^\top)G^\top\|_2$"];
% Keep formulas readable in headless exports; LaTeX versions live in the index.
display_equations=[ ...
    "||(I - Qv Qv^T) G (I - Qu Qu^T)||_2", "||G (I - Qu Qu^T)||_2"; ...
    "max(||Pi_U - Qu Qu^T||_2, ||Pi_V - Qv Qv^T||_2)", "||Pi_U - Qu Qu^T||_2"; ...
    "||(I - Qv Qv^T) G||_2", "||(I - Qu Qu^T) G^T||_2"];
approximation_formulas=["LS RandRAND: "+equations(1,1)+"; Newton, C-RandRAND, Nyström: "+equations(1,2), ...
    "LS RandRAND: "+equations(2,1)+"; Newton, C-RandRAND, Nyström: "+equations(2,2), ...
    "LS RandRAND: "+equations(3,1)+"; Newton, C-RandRAND, Nyström: "+equations(3,2), ...
    "$\sigma_i(G\mathcal P(I_n))$ (singular values, not squared)"];
formulas=table(["matrix/"+matrix_names,"approximation/"+approximation_names]', ...
    [matrix_formulas,approximation_formulas]','VariableNames',{'plot','formula'});
data=struct('operator_id',op.id,'properties',p,'approximation',measurements, ...
    'preconditioned_spectra',spectra,'formulas',formulas,'inputs',inputs);
% All plot values are persisted, including missing/failed diagnostic values.
portfolio_save(fullfile(out,'plot_data.mat'),struct('plot_data',data));
writetable(formulas,fullfile(out,'plot_formulas.csv'));
writetable(table((1:numel(p.sigma_A))',p.sigma_A,'VariableNames',{'index','sigma_A'}),fullfile(matrix,'singular_spectrum.csv'));
writetable(table(spectra.index,p.sigma_A_normal,p.normal_eigenvalues,p.ridge_filter, ...
    'VariableNames',{'index','sigma_A_normal','normal_eigenvalue','ridge_filter'}),fullfile(matrix,'normal_spectrum.csv'));
writetable(table(p.deflation_rank,p.deflation_spectral,p.deflation_frobenius, ...
    'VariableNames',{'rank','spectral_error','frobenius_error'}),fullfile(matrix,'deflation_reference.csv'));
writetable(table((1:op.A_size(1))',p.row_norm,p.left_leverage,p.normalized_left_leverage, ...
    'VariableNames',{'row','row_norm','left_leverage','normalized_left_leverage'}),fullfile(matrix,'row_geometry.csv'));
columns=table((1:op.A_size(2))',p.column_norm,'VariableNames',{'column','column_norm'});
for j=1:numel(p.leading_ranks)
    columns.(sprintf('normalized_right_leverage_rank%d',p.leading_ranks(j)))=p.normalized_leading_right_leverage(:,j);
end
writetable(columns,fullfile(matrix,'column_geometry.csv'));
writematrix(p.column_cosine_similarity,fullfile(matrix,'column_cosine_similarity.csv'));
writetable(measurements,fullfile(approximation,'approximation_metrics.csv'));
writetable(spectra,fullfile(approximation,'preconditioned_spectra.csv'));
% Keep compatible shared figures byte-for-byte, avoiding repeated copies per RHS.
render_key=struct('operator_id',op.id,'properties',portfolio_file_hash(fullfile(matrix,'properties.mat')), ...
    'resolution',cfg.plot_resolution,'font_size',cfg.plot_font_size, ...
    'line_width',cfg.plot_line_width,'colors',cfg.plot_method_colors, ...
    'labels',registry.labels,'implementation',portfolio_file_hash(mfilename('fullpath')+".m"), ...
    'legend',portfolio_file_hash(fullfile(fileparts(mfilename('fullpath')),'portfolio_plot_legend_block.m')));
render_key.inputs=struct;
files=[dir(fullfile(out,'diagnostics','*.mat'));dir(fullfile(out,'reference','factors.mat'))];
for i=1:numel(files)
    render_key.inputs.(matlab.lang.makeValidName(files(i).name))= ...
        portfolio_file_hash(fullfile(files(i).folder,files(i).name));
end
checkpoint=fullfile(out,'operator_plot_checkpoint.mat'); plot_keys=struct;
if isfile(checkpoint), saved=load(checkpoint,'plot_keys'); plot_keys=saved.plot_keys; end
pending=strings(1,0);
for name=reshape(string(plot_files),1,[])
    field=matlab.lang.makeValidName(name);
    if ~isfield(plot_keys,field)||~isequaln(plot_keys.(field),render_key)|| ...
            ~isfile(fullfile(out,name+".png"))||~isfile(fullfile(out,name+".pdf"))
        pending(end+1)=name; %#ok<AGROW>
    end
end
plot_files=pending;
if cfg.plots
    for name=matrix_names
        if ~ismember("matrix/"+name,string(plot_files)), continue; end
        fig=new_figure(cfg); clean=onCleanup(@() close(fig));
        if name=="geometry"
            geometry_plot(fig,p,cfg);
        else
            ax=axes(fig); hold(ax,'on'); grid(ax,'on');
            switch name
                case "singular_spectrum"
                    log_curve(ax,(1:numel(p.sigma_A))',p.sigma_A,'sigma(A)',cfg,[0,0.447,0.741]);
                    yline(ax,sqrt(op.mu),'-.','sqrt(mu)','HandleVisibility','off');
                    ylabel(ax,'Singular value of A'); xlabel(ax,'Descending singular-value index');
                case "normal_spectrum"
                    log_curve(ax,spectra.index,p.normal_eigenvalues,'sigma(G)^2',cfg,[0,0.447,0.741]);
                    yline(ax,op.mu,'-.','mu = 1/rho','HandleVisibility','off');
                    ylabel(ax,'Eigenvalue of G transpose G'); xlabel(ax,'Descending eigenvalue index');
                case "deflation_reference"
                    log_curve(ax,p.deflation_rank,p.deflation_spectral,'Spectral norm',cfg,[0,0.447,0.741]);
                    log_curve(ax,p.deflation_rank,p.deflation_frobenius,'Frobenius norm',cfg,[0.850,0.325,0.098]);
                    xlabel(ax,'Approximation rank k'); ylabel(ax,'Optimal rank-k approximation error');
                case "ridge_filter"
                    plot(ax,spectra.index,p.ridge_filter,'LineWidth',cfg.plot_line_width,'DisplayName','sigma(A)^2 / (sigma(A)^2 + mu)');
                    yline(ax,0.5,'--','HandleVisibility','off'); ylim(ax,[-0.02,1.02]);
                    xlabel(ax,'Descending normal-spectrum index'); ylabel(ax,'ADMM shift filter');
            end
            xline(ax,cfg.l,':','sketch rank','HandleVisibility','off'); legend(ax,'Location','best','Interpreter','none');
            title(ax,[replace(name,'_',' ');sprintf('A: %d x %d; mu=1/rho=%.6g',op.A_size,op.mu)],'Interpreter','none');
        end
        fprintf('Rendering operator %s: matrix/%s\n',op.id,name);
        export_pair(fig,fullfile(matrix,name),cfg); clear clean
    end
    for job=1:3
        name=approximation_names(job);
        if ~ismember("approximation/"+name,string(plot_files)), continue; end
        fig=new_figure(cfg); clean=onCleanup(@() close(fig));
        layout=tiledlayout(fig,1,2,'TileSpacing','loose','Padding','loose');
        for panel=1:2
            ax=nexttile(layout); hold(ax,'on'); grid(ax,'on');
            indices=find(startsWith(registry.ids,'lsrand'));
            label="LS RandRAND";
            if panel==2, indices=find(ismember(registry.ids,["c_randrand","newton","nystrom"])); label="Newton, C-RandRAND, Nystrom"; end
            ax.YScale='log'; shown_values=[];
            for j=1:numel(indices)
                method=registry.ids(indices(j)); row=[];
                if ~isempty(measurements), row=find(measurements.method==method,1); end
                if isempty(row)
                    text(ax,j,1,'not diagnosed','Rotation',90,'HorizontalAlignment','center'); continue
                end
                value=measurements.(name)(row); flag=measurements.(replace(name,'error','flag'))(row);
                if isfinite(value)&&value>=0
                    shown=value; if value==0, shown=eps; end % Display-only zero floor.
                    shown_values(end+1)=shown; %#ok<AGROW>
                    plot(ax,j,shown,'o','Color',cfg.plot_method_colors(indices(j),:),'MarkerFaceColor',cfg.plot_method_colors(indices(j),:),'MarkerSize',9);
                    text(ax,j,shown*1.35,sprintf('value=%.3g; flag=%g',value,flag),'HorizontalAlignment','center','FontSize',9);
                else
                    text(ax,j,1,'NaN/Inf; see CSV','Rotation',90,'HorizontalAlignment','center');
                end
            end
            xticks(ax,1:numel(indices)); xticklabels(ax,registry.labels(indices)); xtickangle(ax,15);
            ax.TickLabelInterpreter='none'; xlim(ax,[0.5,numel(indices)+0.5]);
            % Narrow automatic log limits make MATLAB's vector exporter fail.
            % Match the historical panels' explicit, generous positive limits.
            if ~isempty(shown_values), ylim(ax,[max(realmin,min(shown_values)/3),max(shown_values)*3]); end
            title(ax,[label;display_equations(job,panel)],'Interpreter','none');
            ylabel(ax,'Spectral norm estimate (svds)');
        end
        title(layout,replace(name,'_',' '),'Interpreter','none');
        xlabel(layout,'Q_U, Q_V: orthonormal bases; Pi_U, Pi_V: saved approximate projectors. Zeros displayed at eps; raw values and flags remain in CSV.','FontSize',10);
        fprintf('Rendering operator %s: approximation/%s\n',op.id,name);
        export_pair(fig,fullfile(approximation,name),cfg); clear clean
    end
    if ismember("approximation/preconditioned_spectra",string(plot_files))
    fig=new_figure(cfg); clean=onCleanup(@() close(fig)); ax=axes(fig); hold(ax,'on'); grid(ax,'on');
    for j=1:numel(registry.ids)
        method=registry.ids(j); if ~ismember(method,string(spectra.Properties.VariableNames)), continue; end
        log_curve(ax,spectra.index,spectra.(method),registry.labels(j),cfg,cfg.plot_method_colors(j,:));
    end
    if width(spectra)==1, text(ax,0.5,0.5,'Run reference and diagnose with full_spectra=true','Units','normalized','HorizontalAlignment','center');
    else, legend(ax,'Location','northeast','Interpreter','none'); end
    xlabel(ax,'Descending singular-value index'); ylabel(ax,'Singular value of G P');
    title(ax,sprintf('Actual preconditioned augmented operator; mu=1/rho=%.6g',op.mu));
    export_pair(fig,fullfile(approximation,'preconditioned_spectra'),cfg); clear clean
    end
    if ~isempty(pending)
        for name=pending, plot_keys.(matlab.lang.makeValidName(name))=render_key; end
        portfolio_save(checkpoint,struct('plot_keys',plot_keys));
    end
end
write_index(matrix,op,matrix_names,matrix_formulas,'Matrix properties');
write_index(approximation,op,approximation_names,approximation_formulas,'Approximation properties');
fid=fopen(fullfile(approximation,'README.md'),'a'); clean=onCleanup(@() fclose(fid));
fprintf(fid,'\n[Raw measurements and estimator flags](approximation_metrics.csv) | [Singular spectrum values](preconditioned_spectra.csv)\n\n');
fprintf(fid,'Available spectra: %d of six methods. Baseline has no subspace approximation, so its approximation errors are undefined. Missing diagnostics and nonfinite values are shown explicitly.\n',width(spectra)-1);
end

function fig=new_figure(cfg)
fig=figure('Visible','off','Color','w','Position',[50,50,1400,900]);
set(fig,'DefaultAxesFontSize',cfg.plot_font_size);
end
function export_pair(fig,file,cfg)
drawnow;
exportgraphics(fig,file+".png",'Resolution',cfg.plot_resolution);
exportgraphics(fig,file+".pdf",'ContentType','vector');
end
function log_curve(ax,x,y,label,cfg,color)
ax.YScale='log'; shown=y; positive=y(isfinite(y)&y>0);
floor_value=eps; if ~isempty(positive), floor_value=max(realmin,min(positive)/10); end
shown(y==0)=floor_value;
plot(ax,x,shown,'DisplayName',label,'LineWidth',cfg.plot_line_width,'Color',color);
if any(y==0)
    text(ax,0.02,0.03,sprintf('Zeros displayed at %.2g; raw values saved',floor_value),'Units','normalized','FontSize',9);
end
end
function geometry_plot(fig,p,cfg)
layout=tiledlayout(fig,2,2,'TileSpacing','loose','Padding','loose');
ax=nexttile(layout); plot(ax,p.row_norm,'LineWidth',cfg.plot_line_width); grid(ax,'on');
xlabel(ax,'Primal coordinate (row of A)'); ylabel(ax,'Euclidean row norm'); title(ax,'Row norm of the actual A');
ax=nexttile(layout); plot(ax,p.normalized_left_leverage,'LineWidth',cfg.plot_line_width); grid(ax,'on');
xlabel(ax,'Primal coordinate'); ylabel(ax,'(m/r) diag(U_r U_r transpose)'); title(ax,sprintf('Normalized left leverage (rank %d)',p.numerical_rank));
if p.numerical_rank==p.A_size(1), ylim(ax,[0,1.1]); end % Do not magnify SVD roundoff around one.
ax=nexttile(layout); imagesc(ax,p.column_cosine_similarity,[-1,1]); colorbar(ax);
xlabel(ax,'Constraint coordinate (column of A)'); ylabel(ax,'Constraint coordinate'); title(ax,'Column cosine similarity; zero columns undefined');
ax=nexttile(layout); hold(ax,'on'); grid(ax,'on'); handles=gobjects(1,numel(p.leading_ranks));
for j=1:numel(p.leading_ranks)
    handles(j)=plot(ax,p.normalized_leading_right_leverage(:,j),'DisplayName',sprintf('rank %d',p.leading_ranks(j)),'LineWidth',cfg.plot_line_width);
end
if ~isempty(p.leading_ranks), legend(ax,handles,compose('rank %d',p.leading_ranks),'Location','northeast'); end
xlabel(ax,'Constraint coordinate'); ylabel(ax,'(n/j) diag(V_j V_j transpose)'); title(ax,'Normalized leading right leverage');
title(layout,sprintf('A: %d x %d; ADMM multiplier coordinates; mu=%.6g',p.A_size,p.mu));
end
function write_index(folder,op,names,formulas,heading)
fid=fopen(fullfile(folder,'README.md'),'w'); clean=onCleanup(@() fclose(fid));
fprintf(fid,'# %s\n\n[Shared operator](../README.md) | [Overall report](../../../report/README.md) | [All numerical plot data](../plot_data.mat) | [Formulas](../plot_formulas.csv)\n\n',heading);
fprintf(fid,'Operator `%s`; rho=%.17g; mu=1/rho=%.17g. A: %d x %d; G: %d x %d.\n\n',op.id,op.rho,op.mu,op.A_size,op.G_size);
fprintf(fid,'A=H^(-1/2) C^T T^(1/2); G=[A;sqrt(mu) I]. The filter uses the ADMM penalty shift, not a financial ridge. These properties are shared by every RHS using this operator.\n\n');
for j=1:numel(names)
    name=names(j); fprintf(fid,'## %s\n\n%s\n\n',replace(name,'_',' '),formulas(j));
    if isfile(fullfile(folder,name+".png"))
        fprintf(fid,'[<img src="%s.png" width="600">](%s.png)\n\n[PNG](%s.png) | [PDF](%s.pdf)\n\n',name,name,name,name);
    else, fprintf(fid,'Figure not generated; enable plots=true.\n\n'); end
end
if endsWith(string(folder),'matrix')
    fprintf(fid,'[Checkpointed matrix properties](properties.mat) | [Singular values](singular_spectrum.csv) | [Normal spectrum and filter](normal_spectrum.csv) | [Deflation reference](deflation_reference.csv) | [Row geometry](row_geometry.csv) | [Column geometry](column_geometry.csv) | [Cosine similarities](column_cosine_similarity.csv)\n\n');
    fprintf(fid,'For wide A, the normal spectrum contains n entries including structural right-nullspace values mu. Rank r uses max(m,n)*eps(sigma_1(A)); leverage is normalized by its actual subspace dimension. Cosine similarity uses the actual uncentered A columns; zero columns are NaN.\n\n');
    fprintf(fid,'[Final portfolio weights](../../../report/README.md) belong to the captured optimizer trajectory, rather than an individual inner linear system.\n');
end
end
