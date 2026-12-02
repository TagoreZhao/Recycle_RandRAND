function saved = portfolio_load_sketches(file,varargin)
%PORTFOLIO_LOAD_SKETCHES Load saved draws without generating new sketches.
saved=load(file,varargin{:});
end
