function lagged = mlag(series, count)
% Project-written test helper for the column-vector calls in Patton's selector.
lagged = zeros(length(series), count);
for lag = 1:count
    lagged(lag+1:end, lag) = series(1:end-lag);
end
end
