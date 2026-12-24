#ifndef ATMSIM_PLOTFILE2DCATALOG_H_
#define ATMSIM_PLOTFILE2DCATALOG_H_

#include <string>

#include <AMReX_Vector.H>

namespace plotfile_slab
{

enum class DiagnosticKey
{
    SurfaceElevation,
    ObstacleHeights,
    SurfaceTypeMask,
    MapScaleFactor,
    CellLatitude,
    CellLongitude,
    FrictionVelocity,
    ConvectiveVelocity,
    TemperatureScale,
    HumidityScale,
    MoLen,
    BoundaryLayerHeight,
    SurfaceTheta,
    SurfaceHumidity,
    Z0,
    GridWindX10m,
    GridWindY10m,
    EastWind10m,
    NorthWind10m,
    OLR,
    TerrainShadow,
    ImmersedBlocked,
    ReliefDirectFactor,
    ImmersedDirectFactor,
    GroundDirectFactor,
    TerrainCosIncidence,
    PreShadingShortwaveDown,
    TerrainShadedShortwaveDown,
    BuildingShadedShortwaveDown,
    CombinedShadedShortwaveDown,
    EbalSurfaceTemperature,
    EbalSurfaceMoisture,
    EbalSensibleHeatFlux,
    EbalLatentHeatFlux,
    EbalGroundHeatFlux,
    EbalSurfaceHeatCapacity,
    EbalSoilWaterCoefficient,
    EbalBareSoilEvaporationShare,
    EbalLeafAreaIndex,
    EbalShortwaveNet,
    IbEbalGroundShadow,
    EbalLongwaveNet,
    IbEbalGroundWallView,
    EbalDeepSoilTemperature,
    EbalDeepWaterContent,
    EbalGroundAlbedo,
    EbalGroundEmissivity,
    EbalRainRate,
    EbalRainTotal,
    EbalRunoffTotal,
    EbalDrainageTotal,
    EbalEvaporationTotal,
    EbalSnowWaterEquivalent,
    EbalSnowfallTotal,
    EbalSnowSublimationTotal,
    EbalSnowMeltTotal,
    EbalSnowDensity,
    EbalSnowAlbedo,
    EbalSurfaceLayerIceContent,
    EbalDeepLayerIceContent,
    EbalSurfaceLayerFreezeTotal,
    EbalSurfaceLayerMeltTotal,
    EbalDeepLayerFreezeTotal,
    EbalDeepLayerMeltTotal,
    EbalSoilWaterFactor,
    EbalVegetatedFraction,
    EbalCanopyResistance,
    EbalSoilResistance,
    EbalSoilPoreHumidity,
    EbalCanopyVaporDeficitParam,
    EbalShortwaveDown,
    EbalLongwaveDown,
    SurfaceHeatFluxLegacy,
    SurfaceMoistureFluxLegacy,
    GroundPressure,
    ReducedSeaPressure,
    FalloutTotalAccumulated,
    FalloutRainAccumulated,
    FalloutSnowAccumulated,
    FalloutGraupelAccumulated,
    FalloutHailAccumulated,
    FalloutFrozenAccumulated,
    ColumnVaporMass,
    ColumnCloudLiquidMass,
    ColumnCloudIceMass,
    ColumnRainMass,
    ColumnSnowMass,
    ColumnGraupelMass,
    CloudShortwaveOpticalDepth,
    CloudReflectanceProxy,
    SurfaceOrigin,
    SensibleEnergyFlux,
    LatentEnergyFlux,
    NativeFrictionVelocity,
    NativeMoLen,
    NativeSurfaceVirtualThetaFlux,
    InversionHeightByGradient,
    BoundaryLayerHeightFromTke,
    CloudTopAltitude,
    CloudBaseAltitude,
    LandSurfaceRadiativeTemperature,
    LandSurfaceBulkEmissivity,
    LandSurfaceDirectVisAlbedo,
    LandSurfaceDirectNirAlbedo,
    LandSurfaceDiffuseVisAlbedo,
    LandSurfaceDiffuseNirAlbedo,
    LandSurfaceZenithCosine,
    LandSurfaceShortwaveDown,
    LandSurfaceShortwaveDirectVisDown,
    LandSurfaceShortwaveDirectNirDown,
    LandSurfaceShortwaveDiffuseVisDown,
    LandSurfaceShortwaveDiffuseNirDown,
    LandSurfaceLongwaveDown,
    LandSurfaceGroundOrSnowFlux,
    LandSurfaceNetLongwaveUp,
    LandSurfaceCanopyAbsorbedSolar,
    LandSurfaceGroundAbsorbedSolar,
    LandSurfaceBroadbandAlbedo,
    LandSurfaceSurfaceRunoff,
    LandSurfaceSubsurfaceRunoff,
    LandSurfaceSnowWaterEquivalent,
    LandSurfaceSnowDepth,
    LandSurfaceVegetatedTemperature2m,
    LandSurfaceBareTemperature2m,
    LandSurfaceVegetatedVaporMixingRatio2m,
    LandSurfaceBareVaporMixingRatio2m,
    LandSurfaceVegetationFraction,
    ScreenAirTemp,
    ScreenVaporMixRatio,
    NearSurfaceOriginCode,
    SoilLayerBase
};

enum class DiagnosticGroup
{
    Geometry,
    SurfaceBoundary,
    RadiativeTransfer,
    SurfaceExchange,
    PBL,
    SurfaceConditions,
    SurfaceFallout,
    ColumnTotals,
    LandModelHost,
    LowLevel,
    InterpolatedLevel
};

enum class AbsentFieldPolicy
{
    NeverMissing,
    ZeroFillIfAbsent,
    SentinelFillIfAbsent
};

struct DiagnosticSpec
{
    DiagnosticKey id;
    const char* name;
    const char* verbose_name;
    const char* units;
    DiagnosticGroup category;
    AbsentFieldPolicy absent_field_policy;
};

const amrex::Vector<DiagnosticSpec>& registered_diagnostics ();

amrex::Vector<std::string> registered_diagnostic_names ();

const DiagnosticSpec* lookup_diagnostic (const std::string& name);

amrex::Vector<std::string> soil_layer_diagnostic_names (int soil_layer_total);
amrex::Vector<std::string>
soil_layer_diagnostic_names (const amrex::Vector<std::string>& lsm_active_field_names);
const DiagnosticSpec* lookup_dynamic_soil_diagnostic (const std::string& name);
bool is_soil_layer_diagnostic_name (const std::string& name);

}

#endif
