{
  description = "Development environment for football motion training data";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        {
          default = pkgs.mkShell {
            packages = with pkgs; [
              python311
              uv
              just
              git
              git-lfs
              cmake
              ninja
              pkg-config
              gcc
            ];

            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (with pkgs; [
              stdenv.cc.cc.lib
              zlib
              glib
              libGL
              libglvnd
              libx11
              libxext
              libxrandr
              libxi
              libxcursor
              # Loaded dynamically by Pyglet's X11 viewer and GLFW's Wayland backend.
              libxrender
              libxfixes
              libxinerama
              libxxf86vm
              wayland
              libxkbcommon
            ]) + ":/run/opengl-driver/lib";

            UV_PYTHON = "${pkgs.python311}/bin/python3.11";
            UV_PYTHON_DOWNLOADS = "never";
            # Triton otherwise invokes /sbin/ldconfig, which NixOS does not provide.
            TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";
          };
        });
    };
}
