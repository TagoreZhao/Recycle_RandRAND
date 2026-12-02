function provenance=portfolio_source_provenance()
%PORTFOLIO_SOURCE_PROVENANCE Pin experiment and shared numerical MATLAB sources.
here=fileparts(mfilename('fullpath')); root=fileparts(fileparts(fileparts(here)));
files=[dir(fullfile(here,'*.m'));dir(fullfile(root,'+src','**','*.m'))];
records=struct('path',{},'sha256',{});
for i=1:numel(files)
    file=fullfile(files(i).folder,files(i).name);
    records(i).path=string(file(numel(root)+2:end)); %#ok<AGROW>
    records(i).sha256=portfolio_file_hash(file);
end
[status,revision]=system('git rev-parse HEAD');
if status~=0, revision='unavailable'; end
provenance=struct('repository_revision',string(strtrim(revision)),'matlab',string(version), ...
    'implementation_files',records,'implementation_id',portfolio_hash(records));
end
