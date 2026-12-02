function portfolio_metric_plots(cfg,replay,id,registry,fields,histories,adopt)
%PORTFOLIO_METRIC_PLOTS Checkpoint complete figure pairs independently of solves.
% adopt is only for known compatible legacy figures produced by the same recipe.
if nargin<7, adopt=false; end
plots=fullfile(replay,'metrics'); if ~isfolder(plots), mkdir(plots); end
key=struct('system_id',id,'resolution',cfg.plot_resolution,'max_iterations',cfg.plot_max_iterations, ...
    'font_size',cfg.plot_font_size,'line_width',cfg.plot_line_width,'colors',cfg.plot_method_colors,'labels',registry.labels, ...
    'groups',registry.groups,'fields',fields,'implementation',portfolio_file_hash(mfilename('fullpath')+".m"));
key.solves=struct;
for method=registry.ids
    file=fullfile(replay,'solves',method+".mat");
    if isfile(file), key.solves.(method)=portfolio_file_hash(file); end
end
complete=true;
for name=fields
    complete=complete&&isfile(fullfile(plots,name+".png"))&&isfile(fullfile(plots,name+".pdf"));
end
checkpoint=fullfile(plots,'plot_checkpoint.mat');
if isfile(checkpoint)&&complete
    saved=load(checkpoint,'plot_key');
    if isequaln(saved.plot_key,key), return; end
end
if adopt
    assert(complete,'portfolio:IncompletePlots','Cannot adopt incomplete plot pairs.');
else
    for name=fields
        fig=figure('Visible','off','Color','w','Units','pixels','Position',[50,50,1000,800], ...
            'DefaultAxesFontSize',cfg.plot_font_size);
        clean=onCleanup(@() close(fig));
        ax=axes(fig,'Units','normalized','Position',[0.11,0.33,0.85,0.59], ...
            'PositionConstraint','innerposition');
        ax.YScale='log'; hold(ax,'on'); grid(ax,'on'); shown_methods=zeros(1,0);
        for j=1:numel(histories)
            h=histories{j}; if isempty(h), continue; end
            style='-'; if registry.groups(j)=="power", style='--'; end
            shown=true(height(h),1); if ~isempty(cfg.plot_max_iterations), shown=h.iteration<=cfg.plot_max_iterations; end
            semilogy(ax,h.iteration(shown),abs(h.(name)(shown)),style,'Color',cfg.plot_method_colors(j,:),'LineWidth',cfg.plot_line_width);
            shown_methods(end+1)=j; %#ok<AGROW>
        end
        if ~isempty(shown_methods)
            xlabel(ax,'LSQR iteration'); ylabel(ax,strrep(name,'_',' '));
            title(ax,sprintf('Captured ADMM system %d',id));
            bottom_legend(fig,registry,shown_methods,cfg);
            drawnow;
            exportgraphics(fig,fullfile(plots,name+".png"),'Resolution',cfg.plot_resolution);
            exportgraphics(fig,fullfile(plots,name+".pdf"),'ContentType','vector');
        end
        clear clean
    end
end
portfolio_save(checkpoint,struct('plot_key',key));
prep.write_json(fullfile(plots,'plot_checkpoint.json'),key);
end

function bottom_legend(fig,registry,methods,cfg)
% Explicit legend geometry avoids headless MATLAB legend-sizing/clipping bugs.
ax=axes(fig,'Units','normalized','Position',[0.11,0.035,0.85,0.18], ...
    'Visible','off','XLim',[0,1],'YLim',[0,1]); hold(ax,'on');
rectangle(ax,'Position',[0,0,1,1],'EdgeColor',[0.4,0.4,0.4],'LineWidth',0.7);
rows=ceil(numel(methods)/2);
for k=1:numel(methods)
    j=methods(k); x=0.5*mod(k-1,2); y=1-(floor((k-1)/2)+0.5)/rows;
    style='-'; if registry.groups(j)=="power", style='--'; end
    plot(ax,x+[0.025,0.095],[y,y],'Color',cfg.plot_method_colors(j,:), ...
        'LineStyle',style,'LineWidth',cfg.plot_line_width);
    text(ax,x+0.12,y,registry.labels(j),'Interpreter','none', ...
        'HorizontalAlignment','left','VerticalAlignment','middle', ...
        'FontSize',cfg.plot_font_size,'Clipping','on');
end
end
