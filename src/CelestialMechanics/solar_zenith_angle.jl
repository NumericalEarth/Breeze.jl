#####
##### Solar zenith angle calculation
#####
##### Computes the cosine of the solar zenith angle from:
##### - DateTime (from model clock)
##### - Latitude (in degrees)
##### - Longitude (in degrees)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the day of year (1-365/366) for a given `AbstractDateTime`.
"""
day_of_year(dt::AbstractDateTime) = Dates.dayofyear(dt)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the solar declination angle (in radians) for a given day of year.

Uses the approximation by [Spencer (1971)](@cite spencer1971fourier):

```math
δ = 0.006918 - 0.399912 \\cos(γ) + 0.070257 \\sin(γ)
    - 0.006758 \\cos(2γ) + 0.000907 \\sin(2γ)
    - 0.002697 \\cos(3γ) + 0.00148 \\sin(3γ)
```

where ``γ = 2π (d - 1) / 365`` is the fractional year in radians
and ``d`` is the day of year.

# References

* Spencer, J. W. (1971) Fourier series representation of the position of the sun. Search, 2, 162-172.
"""
function solar_declination(day_of_year)
    # Fractional year in radians
    γ = 2π * (day_of_year - 1) / 365

    # Solar declination (radians) - Spencer (1971) approximation
    δ = 0.006918 - 0.399912 * cos(γ) + 0.070257 * sin(γ) -
        0.006758 * cos(2γ) + 0.000907 * sin(2γ) -
        0.002697 * cos(3γ) + 0.00148 * sin(3γ)

    return δ
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the factor ``(r₀ / r)²`` by which the solar irradiance at the top of the atmosphere differs
from the solar constant on day `day_of_year`, where ``r`` is the Earth–Sun distance and ``r₀`` its mean.
It is largest near perihelion in early January (about 1.034) and smallest near aphelion in early July (about 0.967).

Uses the approximation by [Spencer (1971)](@cite spencer1971fourier):

```math
(r₀ / r)² = 1.000110 + 0.034221 \\cos(γ) + 0.001280 \\sin(γ) + 0.000719 \\cos(2γ) + 0.000077 \\sin(2γ)
```

where ``γ = 2π (d - 1) / 365`` is the fractional year in radians and ``d`` is the day of year.

```jldoctest
julia> using Breeze.CelestialMechanics: earth_sun_distance_factor

julia> round(earth_sun_distance_factor(3), digits=3)
1.035

julia> round(earth_sun_distance_factor(185), digits=3)
0.967
```
"""
function earth_sun_distance_factor(day_of_year)
    γ = 2π * (day_of_year - 1) / 365
    return 1.000110 + 0.034221 * cos(γ) + 0.001280 * sin(γ) + 0.000719 * cos(2γ) + 0.000077 * sin(2γ)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the equation of time (in minutes) for a given day of year.

This accounts for the difference between mean solar time and apparent solar time
due to the eccentricity of Earth's orbit and the obliquity of the ecliptic.

Uses the approximation by [Spencer (1971)](@cite spencer1971fourier); see [`solar_declination`](@ref).

# References

* Spencer, J. W. (1971) Fourier series representation of the position of the sun. Search, 2, 162-172.
"""
function equation_of_time(day_of_year)
    # Fractional year in radians
    γ = 2π * (day_of_year - 1) / 365

    # Equation of time in minutes - Spencer (1971)
    eot = 229.18 * (0.000075 + 0.001868 * cos(γ) - 0.032077 * sin(γ) -
                    0.014615 * cos(2γ) - 0.040849 * sin(2γ))

    return eot
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the hour angle (in radians) for a given datetime and longitude.

The hour angle ``ω`` is zero at solar noon and increases by 15° per hour
(Earth rotates 360°/24h = 15°/h).

# Arguments
- `datetime`: UTC datetime
- `longitude`: longitude in degrees (positive East)
"""
function hour_angle(datetime::AbstractDateTime, longitude)
    # Day of year for equation of time
    doy = day_of_year(datetime)
    eot = equation_of_time(doy)

    return hour_angle(utc_hour(datetime), eot / 60, longitude)
end

# UTC hour as a decimal
utc_hour(datetime::AbstractDateTime) = Dates.hour(datetime) + Dates.minute(datetime) / 60 + Dates.second(datetime) / 3600

# The hour angle (radians) from the UTC hour, the equation of time in hours, and the longitude in degrees
@inline function hour_angle(hour_utc, equation_hours, longitude)
    # Time offset due to longitude (in hours, 15° per hour)
    time_offset = longitude / 15

    # True solar time (in hours)
    solar_time = hour_utc + time_offset + equation_hours

    # Hour angle: 0 at solar noon, increases by 15° per hour
    # Convert to radians
    return deg2rad(15 * (solar_time - 12))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return what the cosine of the solar zenith angle needs of `datetime` alone, in the float type `FT`:
the sine and the cosine of the solar declination, the UTC hour, and the equation of time in hours.
They are computed once on the host, in `Float64`; a kernel that takes them and the coordinates of a
column in `FT` computes in `FT` only (see [`cos_solar_zenith_angle`](@ref)).
"""
function solar_date_parameters(FT, datetime::AbstractDateTime)
    doy = day_of_year(datetime)
    δ = solar_declination(doy)
    return (sin_declination = convert(FT, sin(δ)),
            cos_declination = convert(FT, cos(δ)),
            utc_hour = convert(FT, utc_hour(datetime)),
            equation_hours = convert(FT, equation_of_time(doy) / 60))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the cosine of the solar zenith angle for a given datetime and location.

The solar zenith angle ``θ_z`` satisfies:

```math
\\cos(θ_z) = \\sin(φ) \\sin(δ) + \\cos(φ) \\cos(δ) \\cos(ω)
```

where:
- ``φ`` is the latitude
- ``δ`` is the solar declination
- ``ω`` is the hour angle

# Arguments
- `datetime`: UTC datetime
- `latitude`: latitude in degrees (positive North)
- `longitude`: longitude in degrees (positive East)

# Returns
A value between -1 and 1. Negative values indicate the sun is below the horizon.
"""
function cos_solar_zenith_angle(datetime::AbstractDateTime, longitude, latitude)
    return cos_solar_zenith_angle(solar_date_parameters(Float64, datetime), longitude, latitude)
end

# From the parameters of the date (`solar_date_parameters`): the arithmetic is in their float type and
# that of the coordinates
@inline function cos_solar_zenith_angle(date::NamedTuple, longitude, latitude)
    φ = deg2rad(latitude)
    ω = hour_angle(date.utc_hour, date.equation_hours, longitude)

    cos_θz = sin(φ) * date.sin_declination + cos(φ) * date.cos_declination * cos(ω)

    return cos_θz
end

const SingleColumnGrid = RectilinearGrid{<:Any, <:Flat, <:Flat, <:Bounded}

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the cosine of the solar zenith angle for the grid's location.

For single-column grids with `Flat` horizontal topology,
extracts latitude from the y-coordinate and longitude from the x-coordinate.
"""
function cos_solar_zenith_angle(i, j, grid::SingleColumnGrid, datetime::AbstractDateTime)
    λ = xnode(i, j, 1, grid, Center(), Center(), Center())
    φ = ynode(i, j, 1, grid, Center(), Center(), Center())
    return cos_solar_zenith_angle(datetime, λ, φ)
end
