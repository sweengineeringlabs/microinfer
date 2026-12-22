use synchronous_workload_pattern::ExecutionPolicy;
use synchronous_workload_pattern::policy::{
    PolicyError, PolicyResolver, ResolvePolicyResolverRequest, ResolvePolicyResolverResponse,
};

/// Static [`PolicyResolver`] returning a fixed [`ExecutionPolicy`].
pub struct SpiPolicyResolver(ExecutionPolicy);

impl From<ExecutionPolicy> for SpiPolicyResolver {
    fn from(policy: ExecutionPolicy) -> Self {
        Self(policy)
    }
}

impl PolicyResolver for SpiPolicyResolver {
    fn resolve(
        &self,
        _req: ResolvePolicyResolverRequest,
    ) -> Result<ResolvePolicyResolverResponse, PolicyError> {
        Ok(ResolvePolicyResolverResponse::new(self.0))
    }
}
