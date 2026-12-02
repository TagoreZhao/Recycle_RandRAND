function portfolio_weights_plot(weights,portfolio,cfg,out)
%PORTFOLIO_WEIGHTS_PLOT Plot the final captured ADMM weights without clipping.
if ~cfg.plots, return; end
fig=figure('Visible','off','Color','w','Position',[50,50,1500,650]); clean=onCleanup(@() close(fig));
ax=axes(fig); bar(ax,weights.weight); grid(ax,'on');
step=max(1,ceil(height(weights)/40)); indices=1:step:height(weights);
xticks(ax,indices); xticklabels(ax,weights.symbol(indices)); xtickangle(ax,90);
xlabel(ax,'Stock in model order (all weights shown; ticker labels sampled)'); ylabel(ax,'Final ADMM portfolio weight');
title(ax,sprintf('Captured portfolio: %s; budget error %.2e; minimum weight %.2e', ...
    portfolio.status,portfolio.budget_error,portfolio.minimum_weight),'Interpreter','none');
exportgraphics(fig,fullfile(out,'portfolio_weights.png'),'Resolution',cfg.plot_resolution);
exportgraphics(fig,fullfile(out,'portfolio_weights.pdf'),'ContentType','vector');
end
