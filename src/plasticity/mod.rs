pub mod btsp;
pub mod stdp_three_factor;

pub use btsp::{BtspRule, BTSP_LR, BTSP_PLATEAU_THRESHOLD, BTSP_TAU_ELIGIBILITY_MS};
pub use stdp_three_factor::{apply_multiplicative_scaling, AstrocyteGate, mean_alive_metaplasticity, ThreeFactorStdp};
