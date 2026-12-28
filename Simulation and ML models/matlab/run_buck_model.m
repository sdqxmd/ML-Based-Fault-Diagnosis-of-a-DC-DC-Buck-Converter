function result = run_buck_model(run_id, show_plot)
%RUN_BUCK_MODEL Simulate one case from data/run_metadata.csv in Simulink.
%   run_buck_model          simulates run 21 (normal operation, load step)
%   run_buck_model(41)      simulates run 41 (open-switch fault)
%   r = run_buck_model(81, false) returns the signals without a plot
%
%   Runs 1-40: normal, 41-80: open switch, 81-120: capacitor degradation,
%   121-160: output-voltage sensor fault.
%   Signals are noise-free. The Python simulator adds measurement noise.

if nargin < 1, run_id = 21; end
if nargin < 2, show_plot = true; end

here = fileparts(mfilename('fullpath'));
meta = readtable(fullfile(here, '..', 'data', 'run_metadata.csv'));
c = meta(meta.run_id == run_id, :);
assert(height(c) == 1, 'run_id must be from 1 to 160.');

model = 'buck_fault_model';
load_system(fullfile(here, [model '.slx']));
in = Simulink.SimulationInput(model);

% Fixed design values (same as python/01_simulate_buck_dataset.py)
fixed = struct('L_val', 470e-6, 'fs', 20e3, 'Vref', 12, ...
               'Kp', 0.02, 'Ki', 45, 't_event', 0.036);
names = fieldnames(fixed);
for k = 1:numel(names)
    in = in.setVariable(names{k}, fixed.(names{k}));
end

% Operating point and fault settings of the selected run
names = {'Vin_base', 'Vin_step', 'R_base', 'R_step', 'C_val', 'ESR_val', ...
         'sw_fault_enable', 'sens_gain', 'sens_offset'};
for k = 1:numel(names)
    in = in.setVariable(names{k}, c.(names{k}));
end

out = sim(in);
[result.time_s, result.vout_m] = unpack(out, 'log_vout');
[t_i, i_l] = unpack(out, 'log_iL');
[t_d, duty] = unpack(out, 'log_duty');
result.iL_m = interp1(t_i, i_l, result.time_s);
result.duty = interp1(t_d, duty, result.time_s);

if show_plot
    t = result.time_s * 1e3;
    figure('Name', sprintf('Run %d', run_id));
    subplot(3, 1, 1); plot(t, result.vout_m); grid on; ylabel('v_{out,m} (V)');
    title(sprintf('Run %d: %s', run_id, strrep(char(c.fault_name), '_', ' ')));
    subplot(3, 1, 2); plot(t, result.iL_m); grid on; ylabel('i_L (A)');
    subplot(3, 1, 3); plot(t, result.duty); grid on; ylabel('Duty'); xlabel('Time (ms)');
end
end

function [t, y] = unpack(out, name)
% Read a To Workspace signal in any of its save formats.
s = out.get(name);
if isa(s, 'timeseries')
    t = s.Time; y = s.Data;
elseif isstruct(s)
    t = s.time; y = s.signals.values;
else
    t = out.tout; y = s;
end
t = t(:); y = double(squeeze(y)); y = y(:);
[t, keep] = unique(t, 'last');
y = y(keep);
end
