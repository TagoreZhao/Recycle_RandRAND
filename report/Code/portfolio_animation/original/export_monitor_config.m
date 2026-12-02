function cfg = export_monitor_config(filename,overrides)
%EXPORT_MONITOR_CONFIG Export the central MATLAB config for sequential workers.
if nargin<2, overrides=struct; end
cfg=portfolio_config(overrides);
root=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
for field=["output_folder","dataset_root"]
    value=char(cfg.(field));
    if ~startsWith(value,'/')&&isempty(regexp(value,'^[A-Za-z]:[\\/]', 'once'))
        value=fullfile(root,value);
    end
    cfg.(field)=string(value);
end
settings=cfg; settings.max_restarts=string(cfg.max_restarts);
fid=fopen(filename,'w'); assert(fid>=0,'portfolio:Output','Cannot export monitored configuration.');
cleanup=onCleanup(@() fclose(fid)); fprintf(fid,'%s\n',jsonencode(settings,PrettyPrint=true));
end
