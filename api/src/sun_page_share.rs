//! The sun's pages of one view's graph, held by everyone who fills them: one
//! atlas, one page table and one planner, however many fillers there are.
//!
//! A graph keeps one [`SunPagesSlot`] among what its build shares
//! (`BuildEnv::shared`), and each filler takes the slot's pages from it
//! ([`SunPagesSlot::for_terrain`], [`SunPagesSlot::for_meshes`]). The first
//! makes them, the last to drop them frees them. It needs no other node to
//! have built first, nor the lights' feature to be on: a level without the
//! lights plugin has the pages its terrain asks for. Each view's graph has its
//! own slot, so viewports never share pages.

use crate::sun_page_manager::{SunPageManager, SunPageResources};
use crate::SunLayer;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

struct Shared {
    device: wgpu::Device,
    resources: SunPageResources,
    manager: Mutex<SunPageManager>,
}

/// A filler's hold on the pages. Its resources are read without locking.
#[derive(Clone)]
pub struct SunPages(Arc<Shared>);

impl SunPages {
    fn new(device: &wgpu::Device, manager: SunPageManager) -> Self {
        Self(Arc::new(Shared {
            device: device.clone(),
            resources: manager.resources().clone(),
            manager: Mutex::new(manager),
        }))
    }

    /// The manager, for a step of the frame; not to be held while another
    /// filler runs.
    pub fn lock(&self) -> MutexGuard<'_, SunPageManager> {
        self.0
            .manager
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether `other` holds the same pages.
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::ops::Deref for SunPages {
    type Target = SunPageResources;

    fn deref(&self) -> &SunPageResources {
        &self.0.resources
    }
}

/// Where one graph's fillers find its pages. It does not keep them alive.
///
/// Fillers take the pages in a frame (`prepare` or `execute`), not while the
/// graph builds: a rebuilt graph's slot is handed the running pages
/// ([`Self::adopt`]) before its first frame.
#[derive(Clone, Default)]
pub struct SunPagesSlot(Arc<Mutex<Weak<Shared>>>);

impl SunPagesSlot {
    fn held(&self) -> MutexGuard<'_, Weak<Shared>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pages for terrain whose finest detail is `voxel` m.
    ///
    /// Pages made for meshes alone are planned again from nothing at the
    /// terrain's texels. Pages terrain already made keep theirs, and are
    /// traced again: the new terrain holds nothing in them yet.
    pub fn for_terrain(&self, device: &wgpu::Device, voxel: f64) -> SunPages {
        self.take(
            device,
            || SunPageManager::new(device, "lights", voxel),
            |manager| manager.take_terrain(voxel),
        )
    }

    /// The pages for mesh casters. Take them once and keep them: each call
    /// is a filler that holds nothing yet.
    pub fn for_meshes(&self, device: &wgpu::Device) -> SunPages {
        self.take(
            device,
            || SunPageManager::new_without_terrain(device, "lights"),
            |manager| manager.reports().add_filler(SunLayer::Meshes),
        )
    }

    fn take(
        &self,
        device: &wgpu::Device,
        make: impl FnOnce() -> SunPageManager,
        join: impl FnOnce(&mut SunPageManager),
    ) -> SunPages {
        let mut held = self.held();
        // Pages of a lost device are no use on the next one.
        if let Some(shared) = held.upgrade().filter(|s| s.device == *device) {
            let pages = SunPages(shared);
            join(&mut pages.lock());
            return pages;
        }
        let pages = SunPages::new(device, make());
        *held = Arc::downgrade(&pages.0);
        pages
    }

    /// Puts pages a filler kept through a graph rebuild into the new graph's
    /// slot, so its other fillers find them.
    pub fn adopt(&self, pages: &SunPages) {
        *self.held() = Arc::downgrade(&pages.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> wgpu::Device {
        wgpu::Device::noop(&Default::default()).0
    }

    /// The finest texel (m) the pages are planned at.
    fn finest(pages: &SunPages) -> f64 {
        pages.lock().texel(0)
    }

    #[test]
    fn every_filler_of_a_graph_holds_the_same_pages() {
        let device = device();
        let slot = SunPagesSlot::default();
        let terrain = slot.for_terrain(&device, 0.1);
        let meshes = slot.clone().for_meshes(&device);
        assert!(terrain.same(&meshes));
        assert_eq!(terrain.atlas(), meshes.atlas());
        assert_eq!(terrain.pages_buffer(), meshes.pages_buffer());
        assert_eq!(finest(&meshes), 0.03125);
    }

    #[test]
    fn graphs_do_not_share_pages() {
        let device = device();
        let one = SunPagesSlot::default().for_terrain(&device, 0.1);
        let other = SunPagesSlot::default().for_terrain(&device, 0.1);
        assert!(!one.same(&other));
        assert_ne!(one.atlas(), other.atlas());
    }

    #[test]
    fn terrain_after_meshes_sets_the_finest_texel() {
        let device = device();
        let slot = SunPagesSlot::default();
        let meshes = slot.for_meshes(&device);
        assert_eq!(finest(&meshes), crate::MESH_FINEST_TEXEL);
        let terrain = slot.for_terrain(&device, 1.0);
        assert!(terrain.same(&meshes));
        assert_eq!(finest(&meshes), 0.5);
    }

    #[test]
    fn the_last_filler_frees_the_pages() {
        let device = device();
        let slot = SunPagesSlot::default();
        let first = slot.for_terrain(&device, 1.0);
        let second = slot.for_meshes(&device);
        drop(first);
        assert!(slot.held().upgrade().is_some());
        drop(second);
        assert!(slot.held().upgrade().is_none());
        assert_eq!(finest(&slot.for_terrain(&device, 0.1)), 0.03125);
    }

    #[test]
    fn a_new_device_gets_new_pages() {
        let (old, new) = (device(), device());
        let slot = SunPagesSlot::default();
        let before = slot.for_terrain(&old, 0.1);
        let after = slot.for_terrain(&new, 0.1);
        assert!(!before.same(&after));
    }

    #[test]
    fn a_rebuilt_graph_finds_the_running_pages() {
        let device = device();
        let running = SunPagesSlot::default().for_terrain(&device, 0.1);
        let rebuilt = SunPagesSlot::default();
        rebuilt.adopt(&running);
        assert!(rebuilt.for_meshes(&device).same(&running));
    }
}
