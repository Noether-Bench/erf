#ifndef ATMSIM_ORB_COS_ZENITH_H
#define ATMSIM_ORB_COS_ZENITH_H

#include <vector>
#include <cmath>

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AtmSim_Constants.H>



AMREX_GPU_HOST
AMREX_FORCE_INLINE
void
compute_sun_geometry (double& frac_day,
              double& ellipticity,
              double& perihelion_lon_rad,
              double& mean_lon_equinox,
              double& axial_tilt_rad,
              double& delta,
              double& dist_correction)
{

    double mean_lon;
    double lmm;
    double true_lon;
    double inv_dist_ratio;
    double sinl;
    static constexpr double days_per_year = double(amrex::Real(365.0));
    static constexpr double ve     = double( amrex::Real(80.5));


    mean_lon = mean_lon_equinox + (frac_day - ve)*two*PI/days_per_year;
    lmm   = mean_lon  - perihelion_lon_rad;


    sinl  = std::sin(lmm);
    true_lon  = mean_lon  + ellipticity*( two*sinl + ellipticity*( amrex::Real(1.25)*sin(two*lmm)
                                              + ellipticity*((amrex::Real(13.0)/amrex::Real(12.0))*std::sin(three*lmm) - fourth*sinl)));


    inv_dist_ratio = (one + ellipticity*std::cos(true_lon - perihelion_lon_rad)) / (one - ellipticity*ellipticity);


    delta  = std::asin(std::sin(axial_tilt_rad)*std::sin(true_lon));
    dist_correction   = inv_dist_ratio*inv_dist_ratio;
}


AMREX_GPU_HOST
AMREX_FORCE_INLINE
void
load_orbit_params (int& year_AD,
                double& ellipticity,
                double& axial_tilt,
                double& perihelion_lon,
                double& axial_tilt_rad,
                double& mean_lon_equinox,
                double& perihelion_lon_rad)
{

    int n_tilt_terms  = 47;
    int n_ellip_terms = 19;
    int n_perihelion_terms = 78;
    static constexpr double arcsec_to_deg = double(one)/double(amrex::Real(3600.0));
    static constexpr double deg_to_rad = PI/double(amrex::Real(180.));

    std::vector<double> tilt_amp =  {-amrex::Real(2462.2214466), -amrex::Real(857.3232075), -amrex::Real(629.3231835),
                                 -amrex::Real(414.2804924), -amrex::Real(311.7632587),  amrex::Real(308.9408604),
                                 -amrex::Real(162.5533601), -amrex::Real(116.1077911),  amrex::Real(101.1189923),
                                  -amrex::Real(67.6856209),   amrex::Real(24.9079067),   amrex::Real(22.5811241),
                                  -amrex::Real(21.1648355),  -amrex::Real(15.6549876),   amrex::Real(15.3936813),
                                   amrex::Real(14.6660938),  -amrex::Real(11.7273029),   amrex::Real(10.2742696),
                                    amrex::Real(6.4914588),    amrex::Real(5.8539148),   -amrex::Real(5.4872205),
                                   -amrex::Real(5.4290191),    amrex::Real(5.1609570),    amrex::Real(5.0786314),
                                   -amrex::Real(4.0735782),    amrex::Real(3.7227167),    amrex::Real(3.3971932),
                                   -amrex::Real(2.8347004),   -amrex::Real(2.6550721),   -amrex::Real(2.5717867),
                                   -amrex::Real(2.4712188),    amrex::Real(2.4625410),    amrex::Real(2.2464112),
                                   -amrex::Real(2.0755511),   -amrex::Real(1.9713669),   -amrex::Real(1.8813061),
                                   -amrex::Real(1.8468785),    amrex::Real(1.8186742),    amrex::Real(1.7601888),
                                   -amrex::Real(1.5428851),    amrex::Real(1.4738838),   -amrex::Real(1.4593669),
                                    amrex::Real(1.4192259),   -amrex::Real(1.1818980),    amrex::Real(1.1756474),
                                   -amrex::Real(1.1316126),    amrex::Real(1.0896928)};
    std::vector<double> tilt_rate = {amrex::Real(31.609974), amrex::Real(32.620504), amrex::Real(24.172203),
                                amrex::Real(31.983787), amrex::Real(44.828336), amrex::Real(30.973257),
                                amrex::Real(43.668246), amrex::Real(32.246691), amrex::Real(30.599444),
                                amrex::Real(42.681324), amrex::Real(43.836462), amrex::Real(47.439436),
                                amrex::Real(63.219948), amrex::Real(64.230478),  amrex::Real(1.010530),
                                 amrex::Real(7.437771), amrex::Real(55.782177),  amrex::Real(0.373813),
                                amrex::Real(13.218362), amrex::Real(62.583231), amrex::Real(63.593761),
                                amrex::Real(76.438310), amrex::Real(45.815258),  amrex::Real(8.448301),
                                amrex::Real(56.792707), amrex::Real(49.747842), amrex::Real(12.058272),
                                amrex::Real(75.278220), amrex::Real(65.241008), amrex::Real(64.604291),
                                 amrex::Real(1.647247),  amrex::Real(7.811584), amrex::Real(12.207832),
                                amrex::Real(63.856665), amrex::Real(56.155990), amrex::Real(77.448840),
                                 amrex::Real(6.801054), amrex::Real(62.209418), amrex::Real(20.656133),
                                amrex::Real(48.344406), amrex::Real(55.145460), amrex::Real(69.000539),
                                amrex::Real(11.071350), amrex::Real(74.291298), amrex::Real(11.047742),
                                 amrex::Real(0.636717), amrex::Real(12.844549)};

    std::vector<double> tilt_phase = {amrex::Real(251.9025), amrex::Real(280.8325), amrex::Real(128.3057),
                                amrex::Real(292.7252),  amrex::Real(15.3747), amrex::Real(263.7951),
                                amrex::Real(308.4258), amrex::Real(240.0099), amrex::Real(222.9725),
                                amrex::Real(268.7809), amrex::Real(316.7998), amrex::Real(319.6024),
                                amrex::Real(143.8050), amrex::Real(172.7351),  amrex::Real(28.9300),
                                amrex::Real(123.5968),  amrex::Real(20.2082),  amrex::Real(40.8226),
                                amrex::Real(123.4722), amrex::Real(155.6977), amrex::Real(184.6277),
                                amrex::Real(267.2772),  amrex::Real(55.0196), amrex::Real(152.5268),
                                 amrex::Real(49.1382), amrex::Real(204.6609),  amrex::Real(56.5233),
                                amrex::Real(200.3284), amrex::Real(201.6651), amrex::Real(213.5577),
                                 amrex::Real(17.0374), amrex::Real(164.4194),  amrex::Real(94.5422),
                                amrex::Real(131.9124),  amrex::Real(61.0309), amrex::Real(296.2073),
                                amrex::Real(135.4894), amrex::Real(114.8750), amrex::Real(247.0691),
                                amrex::Real(256.6114),  amrex::Real(32.1008), amrex::Real(143.6804),
                                 amrex::Real(16.8784), amrex::Real(160.6835),  amrex::Real(27.5932),
                                amrex::Real(348.1074),  amrex::Real(82.6496)};


    std::vector<double> ellip_amp = { amrex::Real(0.01860798),  amrex::Real(0.01627522), -amrex::Real(0.01300660),
                                amrex::Real(0.00988829), -amrex::Real(0.00336700),  amrex::Real(0.00333077),
                               -amrex::Real(0.00235400),  amrex::Real(0.00140015),  amrex::Real(0.00100700),
                                amrex::Real(0.00085700),  amrex::Real(0.00064990),  amrex::Real(0.00059900),
                                amrex::Real(0.00037800), -amrex::Real(0.00033700),  amrex::Real(0.00027600),
                                amrex::Real(0.00018200), -amrex::Real(0.00017400), -amrex::Real(0.00012400),
                                amrex::Real(0.00001250)};

    std::vector<double> ellip_rate = { amrex::Real(4.2072050),  amrex::Real(7.3460910), amrex::Real(17.8572630),
                                amrex::Real(17.2205460), amrex::Real(16.8467330),  amrex::Real(5.1990790),
                                amrex::Real(18.2310760), amrex::Real(26.2167580),  amrex::Real(6.3591690),
                                amrex::Real(16.2100160),  amrex::Real(3.0651810), amrex::Real(16.5838290),
                                amrex::Real(18.4939800),  amrex::Real(6.1909530), amrex::Real(18.8677930),
                                amrex::Real(17.4255670),  amrex::Real(6.1860010), amrex::Real(18.4174410),
                                 amrex::Real(0.6678630)};

    std::vector<double> ellip_phase = { amrex::Real(28.620089), amrex::Real(193.788772), amrex::Real(308.307024),
                                amrex::Real(320.199637), amrex::Real(279.376984),  amrex::Real(87.195000),
                                amrex::Real(349.129677), amrex::Real(128.443387), amrex::Real(154.143880),
                                amrex::Real(291.269597), amrex::Real(114.860583), amrex::Real(332.092251),
                                amrex::Real(296.414411), amrex::Real(145.769910), amrex::Real(337.237063),
                                amrex::Real(152.092288), amrex::Real(126.839891), amrex::Real(210.667199),
                                 amrex::Real(72.108838)};


    std::vector<double> perihelion_amp = { amrex::Real(7391.0225890), amrex::Real(2555.1526947), amrex::Real(2022.7629188),
                               -amrex::Real(1973.6517951), amrex::Real(1240.2321818),  amrex::Real(953.8679112),
                                -amrex::Real(931.7537108),  amrex::Real(872.3795383),  amrex::Real(606.3544732),
                                -amrex::Real(496.0274038),  amrex::Real(456.9608039),  amrex::Real(346.9462320),
                                -amrex::Real(305.8412902),  amrex::Real(249.6173246), -amrex::Real(199.1027200),
                                 amrex::Real(191.0560889), -amrex::Real(175.2936572),  amrex::Real(165.9068833),
                                 amrex::Real(161.1285917),  amrex::Real(139.7878093), -amrex::Real(133.5228399),
                                 amrex::Real(117.0673811),  amrex::Real(104.6907281),   amrex::Real(95.3227476),
                                  amrex::Real(86.7824524),   amrex::Real(86.0857729),   amrex::Real(70.5893698),
                                 -amrex::Real(69.9719343),  -amrex::Real(62.5817473),   amrex::Real(61.5450059),
                                 -amrex::Real(57.9364011),   amrex::Real(57.1899832),  -amrex::Real(57.0236109),
                                 -amrex::Real(54.2119253),   amrex::Real(53.2834147),   amrex::Real(52.1223575),
                                 -amrex::Real(49.0059908),  -amrex::Real(48.3118757),  -amrex::Real(45.4191685),
                                 -amrex::Real(42.2357920),  -amrex::Real(34.7971099),   amrex::Real(34.4623613),
                                 -amrex::Real(33.8356643),   amrex::Real(33.6689362),  -amrex::Real(31.2521586),
                                 -amrex::Real(30.8798701),   amrex::Real(28.4640769),  -amrex::Real(27.1960802),
                                  amrex::Real(27.0860736),  -amrex::Real(26.3437456),   amrex::Real(24.7253740),
                                  amrex::Real(24.6732126),   amrex::Real(24.4272733),   amrex::Real(24.0127327),
                                  amrex::Real(21.7150294),  -amrex::Real(21.5375347),   amrex::Real(18.1148363),
                                 -amrex::Real(16.9603104),  -amrex::Real(16.1765215),   amrex::Real(15.5567653),
                                  amrex::Real(15.4846529),   amrex::Real(15.2150632),   amrex::Real(14.5047426),
                                 -amrex::Real(14.3873316),   amrex::Real(13.1351419),   amrex::Real(12.8776311),
                                  amrex::Real(11.9867234),   amrex::Real(11.9385578),   amrex::Real(11.7030822),
                                  amrex::Real(11.6018181),  -amrex::Real(11.2617293),  -amrex::Real(10.4664199),
                                  amrex::Real(10.4333970),  -amrex::Real(10.2377466),   amrex::Real(10.1934446),
                                 -amrex::Real(10.1280191),   amrex::Real(10.0289441),  -amrex::Real(10.0034259)};

    std::vector<double> perihelion_rate = {amrex::Real(31.609974), amrex::Real(32.620504), amrex::Real(24.172203),
                                 amrex::Real(0.636717), amrex::Real(31.983787),  amrex::Real(3.138886),
                                amrex::Real(30.973257), amrex::Real(44.828336),  amrex::Real(0.991874),
                                 amrex::Real(0.373813), amrex::Real(43.668246), amrex::Real(32.246691),
                                amrex::Real(30.599444),  amrex::Real(2.147012), amrex::Real(10.511172),
                                amrex::Real(42.681324), amrex::Real(13.650058),  amrex::Real(0.986922),
                                 amrex::Real(9.874455), amrex::Real(13.013341),  amrex::Real(0.262904),
                                 amrex::Real(0.004952),  amrex::Real(1.142024), amrex::Real(63.219948),
                                 amrex::Real(0.205021),  amrex::Real(2.151964), amrex::Real(64.230478),
                                amrex::Real(43.836462), amrex::Real(47.439436),  amrex::Real(1.384343),
                                 amrex::Real(7.437771), amrex::Real(18.829299),  amrex::Real(9.500642),
                                 amrex::Real(0.431696),  amrex::Real(1.160090), amrex::Real(55.782177),
                                amrex::Real(12.639528),  amrex::Real(1.155138),  amrex::Real(0.168216),
                                 amrex::Real(1.647247), amrex::Real(10.884985),  amrex::Real(5.610937),
                                amrex::Real(12.658184),  amrex::Real(1.010530),  amrex::Real(1.983748),
                                amrex::Real(14.023871),  amrex::Real(0.560178),  amrex::Real(1.273434),
                                amrex::Real(12.021467), amrex::Real(62.583231), amrex::Real(63.593761),
                                amrex::Real(76.438310),  amrex::Real(4.280910), amrex::Real(13.218362),
                                amrex::Real(17.818769),  amrex::Real(8.359495), amrex::Real(56.792707),
                                 amrex::Real(8.448301),  amrex::Real(1.978796),  amrex::Real(8.863925),
                                 amrex::Real(0.186365),  amrex::Real(8.996212),  amrex::Real(6.771027),
                                amrex::Real(45.815258), amrex::Real(12.002811), amrex::Real(75.278220),
                                amrex::Real(65.241008), amrex::Real(18.870667), amrex::Real(22.009553),
                                amrex::Real(64.604291), amrex::Real(11.498094),  amrex::Real(0.578834),
                                 amrex::Real(9.237738), amrex::Real(49.747842),  amrex::Real(2.147012),
                                 amrex::Real(1.196895),  amrex::Real(2.133898),  amrex::Real(0.173168)};

    std::vector<double> perihelion_phase = {amrex::Real(251.9025), amrex::Real(280.8325), amrex::Real(128.3057),
                                amrex::Real(348.1074), amrex::Real(292.7252), amrex::Real(165.1686),
                                amrex::Real(263.7951),  amrex::Real(15.3747),  amrex::Real(58.5749),
                                 amrex::Real(40.8226), amrex::Real(308.4258), amrex::Real(240.0099),
                                amrex::Real(222.9725), amrex::Real(106.5937), amrex::Real(114.5182),
                                amrex::Real(268.7809), amrex::Real(279.6869),  amrex::Real(39.6448),
                                amrex::Real(126.4108), amrex::Real(291.5795), amrex::Real(307.2848),
                                 amrex::Real(18.9300), amrex::Real(273.7596), amrex::Real(143.8050),
                                amrex::Real(191.8927), amrex::Real(125.5237), amrex::Real(172.7351),
                                amrex::Real(316.7998), amrex::Real(319.6024),  amrex::Real(69.7526),
                                amrex::Real(123.5968), amrex::Real(217.6432),  amrex::Real(85.5882),
                                amrex::Real(156.2147),  amrex::Real(66.9489),  amrex::Real(20.2082),
                                amrex::Real(250.7568),  amrex::Real(48.0188),   amrex::Real(8.3739),
                                 amrex::Real(17.0374), amrex::Real(155.3409),  amrex::Real(94.1709),
                                amrex::Real(221.1120),  amrex::Real(28.9300), amrex::Real(117.1498),
                                amrex::Real(320.5095), amrex::Real(262.3602), amrex::Real(336.2148),
                                amrex::Real(233.0046), amrex::Real(155.6977), amrex::Real(184.6277),
                                amrex::Real(267.2772),  amrex::Real(78.9281), amrex::Real(123.4722),
                                amrex::Real(188.7132), amrex::Real(180.1364),  amrex::Real(49.1382),
                                amrex::Real(152.5268),  amrex::Real(98.2198),  amrex::Real(97.4808),
                                amrex::Real(221.5376), amrex::Real(168.2438), amrex::Real(161.1199),
                                 amrex::Real(55.0196), amrex::Real(262.6495), amrex::Real(200.3284),
                                amrex::Real(201.6651), amrex::Real(294.6547),  amrex::Real(99.8233),
                                amrex::Real(213.5577), amrex::Real(154.1631), amrex::Real(232.7153),
                                amrex::Real(138.3034), amrex::Real(204.6609), amrex::Real(106.5938),
                                amrex::Real(250.4676), amrex::Real(332.3345),  amrex::Real(27.3039)};

    double tilt_sum;
    double cos_term_sum;
    double sin_term_sum;
    double quadrant_offset;
    double perihelion_sum;
    double beta;
    double years;
    double ellipticity_sq;
    double ellipticity_cu;
    double years_before_1950;

    double axial_tilt_in = axial_tilt;
    double ellipticity_in = ellipticity;
    double perihelion_lon_in = perihelion_lon;

    if ( year_AD == ORBITAL_YEAR_UNSET ) {

        axial_tilt  = amrex::Real(23.4441);
        ellipticity  = amrex::Real(0.016715);
        perihelion_lon  = amrex::Real(102.7);
        ellipticity_sq = ellipticity*ellipticity;
        ellipticity_cu = ellipticity_sq*ellipticity;

    } else {


        years_before_1950 = double(amrex::Real(1950.0)) - double(year_AD);
        years = - years_before_1950;


        tilt_sum = zero;
        for (int i(0); i<n_tilt_terms; ++i) {
            tilt_sum = tilt_sum + tilt_amp[i]*arcsec_to_deg*std::cos( (tilt_rate[i]*arcsec_to_deg*years + tilt_phase[i]) * deg_to_rad );
        }
        axial_tilt = double(amrex::Real(23.320556)) + tilt_sum;


        cos_term_sum = zero;
        for (int i(0); i<n_ellip_terms; ++i) {
            cos_term_sum = cos_term_sum + ellip_amp[i]*std::cos( (ellip_rate[i]*arcsec_to_deg*years+ellip_phase[i]) * deg_to_rad );
        }

        sin_term_sum = zero;
        for (int i(0); i<n_ellip_terms; ++i) {
            sin_term_sum = sin_term_sum + ellip_amp[i]*std::sin( (ellip_rate[i]*arcsec_to_deg*years+ellip_phase[i]) * deg_to_rad );
        }


        ellipticity_sq = cos_term_sum*cos_term_sum + sin_term_sum*sin_term_sum;
        ellipticity  = std::sqrt(ellipticity_sq);
        ellipticity_cu = ellipticity_sq*ellipticity;

        if (std::fabs(cos_term_sum) <= amrex::Real(1.0e-8)) {
            if (sin_term_sum == zero) {
                quadrant_offset = zero;
            } else if (sin_term_sum < zero) {
                quadrant_offset = amrex::Real(1.5)*PI;
            } else {
                quadrant_offset = half_value*PI;
            }
        } else if (cos_term_sum < zero) {
            quadrant_offset = std::atan(sin_term_sum/cos_term_sum) + PI;
        } else {
            if (sin_term_sum < zero) {
                quadrant_offset = std::atan(sin_term_sum/cos_term_sum) + two*PI;
            } else {
                quadrant_offset = std::atan(sin_term_sum/cos_term_sum);
            }
        }

        perihelion_sum = zero;
        for (int i(0); i<n_perihelion_terms; ++i) {
            perihelion_sum = perihelion_sum + perihelion_amp[i]*arcsec_to_deg*std::sin( (perihelion_rate[i]*arcsec_to_deg*years + perihelion_phase[i]) * deg_to_rad);
        }
        perihelion_lon = quadrant_offset/deg_to_rad + double(amrex::Real(50.439273))*arcsec_to_deg*years + double(amrex::Real(3.392506)) + perihelion_sum;

    }

    if (axial_tilt_in >= zero) { axial_tilt = axial_tilt_in; }
    if (perihelion_lon_in >= zero) { perihelion_lon = perihelion_lon_in; }
    if (ellipticity_in >= zero) {
        ellipticity  = ellipticity_in;
        ellipticity_sq = ellipticity*ellipticity;
        ellipticity_cu = ellipticity_sq*ellipticity;
    }

    if (perihelion_lon < zero) {
        do {
            perihelion_lon += amrex::Real(360.0);
        } while (perihelion_lon < zero);
    }
    if (perihelion_lon >= amrex::Real(360.0)) {
        do {
            perihelion_lon -= amrex::Real(360.0);
        } while (perihelion_lon >= amrex::Real(360.0));
    }


    axial_tilt_rad = axial_tilt*deg_to_rad;


    perihelion_lon_rad = (perihelion_lon + amrex::Real(180.0))*deg_to_rad;


    beta = std::sqrt(one - ellipticity_sq);


    mean_lon_equinox = two*( (amrex::Real(.5)*ellipticity + amrex::Real(.125)*ellipticity_cu)*(one + beta)*std::sin(perihelion_lon_rad)
                   - amrex::Real(.250)*ellipticity_sq*(amrex::Real(.5)    + beta)*std::sin(two*perihelion_lon_rad)
                   + amrex::Real(.125)*ellipticity_cu*(one/three + beta)*std::sin(three*perihelion_lon_rad) );
}


AMREX_GPU_HOST
AMREX_FORCE_INLINE
double
calday_from_date (int year, int mon, int day, int sec)
{
    static constexpr double dpy[] = {zero, double(amrex::Real(31.0)), double(amrex::Real(59.0)),
                                   double(amrex::Real(90.0)), double(amrex::Real(120.0)), double(amrex::Real(151.0)),
                                   double(amrex::Real(181.0)), double(amrex::Real(212.0)), double(amrex::Real(243.0)),
                                   double(amrex::Real(273.0)), double(amrex::Real(304.0)), double(amrex::Real(334.0))};
    const bool is_leap_year = (year % 4 == 0) && ((year % 100 != 0) || (year % 400 == 0));
    double frac_day = one + dpy[mon-1] + double(day - 1) + double(sec) / double(amrex::Real(86400.0));
    if (is_leap_year && mon > 2) { frac_day += one; }
    return frac_day;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
double
cos_zenith_instant (double cal_day, double lat, double lon, double solar_declination_angle)
{
    return std::sin(lat)*std::sin(solar_declination_angle) - std::cos(lat)*std::cos(solar_declination_angle) *
           std::cos((cal_day - std::floor(cal_day))*double(two)*PI + lon);
}

#endif
