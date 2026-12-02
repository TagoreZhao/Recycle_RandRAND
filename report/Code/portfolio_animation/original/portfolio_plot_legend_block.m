function portfolio_plot_legend_block(fig,labels,colors,styles,cfg,position)
%PORTFOLIO_PLOT_LEGEND_BLOCK Fixed left-aligned legend for reliable PNG/PDF exports.
% MATLAB's invisible-figure legend sizing can clip or overlap long labels.
labels=string(labels); styles=string(styles);
ax=axes(fig,'Units','normalized','Position',position,'Visible','off', ...
    'XLim',[0,1],'YLim',[0,1]); hold(ax,'on');
rectangle(ax,'Position',[0,0,1,1],'EdgeColor',[0.4,0.4,0.4],'LineWidth',0.7);
for j=1:numel(labels)
    y=1-(j-0.5)/numel(labels);
    plot(ax,[0.045,0.15],[y,y],'Color',colors(j,:),'LineStyle',styles(j), ...
        'LineWidth',cfg.plot_line_width);
    text(ax,0.19,y,labels(j),'Interpreter','none','HorizontalAlignment','left', ...
        'VerticalAlignment','middle','FontSize',cfg.plot_font_size,'Clipping','on');
end
end
