#include "cuda_step.cuh"

namespace pde::volume::detail {
DeviceResult march_cuda(Grid host, Parameters params, State* cells, Id steps, Id connections,
                        DeviceObserver observer) {
    Buffer<Id> offsets(static_cast<std::size_t>(host.nc) + 1, host.offsets),
        faces(connections, host.faces);
    Buffer<double> volume(host.nc, host.volume);
    Buffer<Face> face(host.nf, host.face);
    Grid m{host.nc, host.nf, offsets.get(), faces.get(), volume.get(), face.get()};
    Buffer<State> state(m.nc, cells), stage(m.nc);
    Buffer<Primitive> q(m.nc);
    Buffer<Slope> s(m.nc);
    Buffer<Flux> flux(m.nf);
    const auto nc = blocks(m.nc);
    Buffer<double> partial(nc);
    Progress progress{};
    Buffer<Progress> cursor(1, &progress);
    check(cudaDeviceSynchronize(), "préparation");
    const auto start = std::chrono::steady_clock::now();
    for (Id k = 0; k < steps; ++k) {
        launch_step(m, params, state.get(), stage.get(), q.get(), s.get(), flux.get(),
                    partial.get(), cursor.get(), k);
        // Détecter un éventuel échec avant de présenter un état à l'observateur.
        const Id accepted = k + 1;
        const bool sample =
            observer.invoke && (accepted == steps || accepted % observer.every == 0);
        if (sample || accepted % 256 == 0 || accepted == steps) {
            check(cudaMemcpy(&progress, cursor.get(), sizeof(progress), cudaMemcpyDeviceToHost),
                  "état du calcul");
            if (progress.failure)
                throw std::runtime_error("CFL ou état CUDA invalide, pas " +
                                         std::to_string(progress.failure));
        }
        if (sample) {
            check(cudaMemcpy(cells, state.get(), m.nc * sizeof(State), cudaMemcpyDeviceToHost),
                  "échantillonnage de la solution");
            if (observer.invoke(observer.context, accepted, progress.time, cells, m.nc)) break;
        }
    }
    const auto elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    // Avec observateur, l'état terminal vient d'être copié, même en cas d'arrêt anticipé.
    if (!observer.invoke)
        check(cudaMemcpy(cells, state.get(), m.nc * sizeof(State), cudaMemcpyDeviceToHost),
              "transfert sortant");
    return {progress.time, elapsed};
}
}  // namespace pde::volume::detail
