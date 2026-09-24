import numpy as np
import os
import struct
from typing import List, Dict, Any
from ase.units import Pascal, _hplanck, kB, _e, _hbar, _amu
from pathlib import Path

boltzmann = kB # eV/kelvin
planck = _hbar  # eV*s
amu = _amu    # kg
def _random_rotation(pos, circlefrac=1.0):
    """
    Apply a random rotation to a set of positions.
    
    Parameters
    ----------
    pos : array_like
        Array of atomic positions (N, 3)
    circlefrac : float, optional
        Fraction of full rotation circle (default: 1.0)
        
    Returns
    -------
    array_like
        Rotated positions
    """
    # Ensure float dtype to avoid casting errors
    pos = np.asarray(pos, dtype=float)
    # Translate to origin
    com = np.average(pos, axis=0)
    pos -= com

    randnums = np.random.uniform(size=(3,))
    theta, phi, z = randnums

    theta = theta * 2.0*circlefrac*np.pi  # Rotation about the pole (Z).
    phi = phi * 2.0*np.pi  # For direction of pole deflection.
    z = z * 2.0*circlefrac  # For magnitude of pole deflection.

    r = np.sqrt(z)
    Vx, Vy, Vz = V = (
        np.sin(phi) * r,
        np.cos(phi) * r,
        np.sqrt(2.0 - z)
        )

    st = np.sin(theta)
    ct = np.cos(theta)
    R = np.array(((ct, st, 0), (-st, ct, 0), (0, 0, 1)))
    M = (np.outer(V, V) - np.eye(3)).dot(R)
    pos = np.einsum('ib,ab->ia', pos, M)
    return pos + com

def _random_translation(pos, rvecs):
    pos = np.asarray(pos, dtype=float)
    pos -= np.average(pos, axis=0)
    rnd = np.random.rand(3)
    new_cos = rnd[0]*rvecs[0] + rnd[1]*rvecs[1] + rnd[2]*rvecs[2]
    return pos + new_cos

def random_position(pos, rvecs):
    """
    Randomly rotate and translate positions within a cell.
    
    Parameters
    ----------
    pos : array_like
        Array of atomic positions (N, 3)
    rvecs : array_like
        Cell vectors (3, 3)
        
    Returns
    -------
    array_like
        Randomly positioned coordinates
    """
    pos = _random_rotation(pos)
    pos = _random_translation(pos, rvecs)
    return pos

class OverlapChecker:
    """Vectorised van der Waals overlap test for a rigid framework.

    ``vdw_overlap`` walks every atom in Python and calls ``get_distances`` once
    per adsorbate atom, so its cost grows with the framework. The framework is
    rigid, so its positions and radii can be replicated into the 27 nearest
    periodic images once and queried with a KD-tree; only the adsorbate pairs
    need per-move work. Results are identical to ``vdw_overlap``.
    """

    def __init__(self, atoms_frame, vdw, atoms_ads=None):
        from scipy.spatial import cKDTree

        self.cell = np.asarray(atoms_frame.get_cell(), dtype=float)
        self.inv_cell = np.linalg.inv(self.cell)
        frame_radii = np.asarray(vdw, dtype=float)[atoms_frame.get_atomic_numbers()]
        shifts = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
                          dtype=float)
        positions = atoms_frame.get_positions()
        self.image_positions = np.concatenate([positions + shift @ self.cell for shift in shifts])
        self.image_radii = np.tile(frame_radii, len(shifts))
        self.max_frame_radius = float(frame_radii.max()) if frame_radii.size else 0.0
        self.tree = cKDTree(self.image_positions)

        # A single shell of images only covers contacts shorter than the cell's
        # narrowest perpendicular width. That holds comfortably for any real
        # framework, but not for degenerate cells, so detect the case and
        # delegate to the reference implementation instead of risking a missed
        # overlap.
        volume = abs(np.linalg.det(self.cell))
        widths = [volume / np.linalg.norm(np.cross(self.cell[i], self.cell[j]))
                  for i, j in ((1, 2), (2, 0), (0, 1))]
        radii = np.asarray(vdw, dtype=float)
        if atoms_ads is not None:
            guest_reach = float(np.nanmax(radii[atoms_ads.get_atomic_numbers()]))
        else:
            guest_reach = float(np.nanmax(radii))
        self.single_shell_is_sufficient = bool(
            (self.max_frame_radius + guest_reach) <= min(widths)
        )

    def _wrap(self, positions):
        fractional = positions @ self.inv_cell
        fractional -= np.floor(fractional)
        return fractional @ self.cell

    def __call__(self, atoms, vdw, n_frame, n_ads, select_ads):
        if not self.single_shell_is_sufficient:
            return vdw_overlap(atoms, vdw, n_frame, n_ads, select_ads)
        positions = atoms.get_positions()
        numbers = atoms.get_atomic_numbers()
        radii = np.asarray(vdw, dtype=float)
        start = n_frame + n_ads * select_ads
        stop = start + n_ads
        # Wrapping into the central cell lets the replicated tree stand in for
        # the minimum-image convention.
        query = self._wrap(positions[start:stop])
        query_radii = radii[numbers[start:stop]]

        for point, radius in zip(query, query_radii):
            for index in self.tree.query_ball_point(point, radius + self.max_frame_radius):
                separation = np.linalg.norm(self.image_positions[index] - point)
                if separation < radius + self.image_radii[index]:
                    return True

        others = np.concatenate([np.arange(n_frame, start), np.arange(stop, len(positions))])
        if others.size:
            others = others.astype(int)
            delta = positions[others][None, :, :] - query[:, None, :]
            fractional = delta @ self.inv_cell
            fractional -= np.round(fractional)
            distances = np.linalg.norm(fractional @ self.cell, axis=2)
            limits = query_radii[:, None] + radii[numbers[others]][None, :]
            if (distances < limits).any():
                return True
        return False


class BufferedEventLog:
    """Append fixed-size binary records without reopening the file each time.

    The previous code called ``open(path, "ab")`` for every logged event. Here
    one handle stays open and records are flushed in blocks, so a crash loses
    at most ``flush_interval`` records rather than corrupting the file.
    """

    def __init__(self, path, flush_interval=256):
        self.path = Path(path)
        self.flush_interval = max(1, int(flush_interval))
        self._handle = None
        self._pending = 0

    def _open(self):
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self.path, "ab")
        return self._handle

    def write(self, payload: bytes) -> None:
        handle = self._open()
        handle.write(payload)
        self._pending += 1
        if self._pending >= self.flush_interval:
            self.flush()

    def flush(self) -> None:
        """Push buffered records to the operating system.

        Deliberately not ``fsync``: that would cost a synchronous round trip on
        every call, and on a parallel filesystem the legacy per-accepted-move
        checkpointing path would then be slower than the unbuffered code this
        replaces. A plain flush survives process death (timeout, exception,
        signal), which is the common failure mode. Readers reconcile a log that
        is shorter than its restart counter rather than assuming durability.
        """
        if self._handle is not None and self._pending:
            self._handle.flush()
            self._pending = 0

    def close(self) -> None:
        """Flush and fsync, then release the handle."""
        self.flush()
        if self._handle is not None:
            os.fsync(self._handle.fileno())
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


def vdw_overlap(atoms, vdw, n_frame, n_ads, select_ads):
    """
    Check for van der Waals overlap between adsorbate and framework.

    Parameters
    ----------
    atoms : ase.Atoms
        Atomic structure
    vdw : dict
        Dictionary mapping atomic numbers to VDW radii
    n_frame : int
        Number of framework atoms
    n_ads : int
        Number of atoms per adsorbate molecule
    select_ads : int
        Index of adsorbate to check
        
    Returns
    -------
    bool
        True if overlap detected, False otherwise
    """
    nat = len(atoms)
    pos, numbers = atoms.get_positions(), atoms.get_atomic_numbers()
    for i_ads in range(n_frame + n_ads*select_ads, n_frame + n_ads*(select_ads+1)):
        dists = atoms.get_distances(i_ads, np.arange(nat), mic=True)
        for i, d in enumerate(dists):
            if i >= n_frame + n_ads*select_ads and i < n_frame + n_ads*(select_ads+1):
                continue
            if d < vdw[numbers[i_ads]] + vdw[numbers[i]]:
                return True
    return False


class EOS:
    """
    Base class for equations of state.
    """
    def __init__(self, mass=0.0):
        self.mass = mass

    def calculate_fugacity(self, T, P):
        """
           Evaluate the excess chemical potential at given external conditions
           **Arguments:**
           T
                Temperature
           P
                Pressure
           **Returns:**
           f
                The fugacity
        """
        mu, Pref = self.calculate_mu_ex(T, P)
        fugacity = np.exp( mu/(boltzmann*T) )*Pref
        return fugacity

    def calculate_mu(self, T, P):
        """
           Evaluate the chemical potential at given external conditions
           **Arguments:**
           T
                Temperature
           P
                Pressure
           **Returns:**
           mu
                The chemical potential
        """
        # Excess part
        mu, Pref = self.calculate_mu_ex(T,P)
        # Ideal gas contribution to chemical potential
        assert self.mass!=0.0
        lambd = 2.0*np.pi*self.mass*boltzmann*T/planck**2
        mu0 = -boltzmann*T*np.log( boltzmann*T/Pref*lambd**1.5)
        return mu0+mu

    def get_Pref(self, T, P0, deviation=1e-3):
        """
           Find a reference pressure at the given temperature for which the
           fluidum is nearly ideal.
           **Arguments:**
           T
                Temperature
           P
                Pressure
           **Optional arguments:**
           deviation
                When the compressibility factor Z deviates less than this from
                1, ideal gas behavior is assumed.
        """
        Pref = P0
        for i in range(100):
            rhoref = self.calculate_rho(T, Pref)
            Zref = Pref/rhoref/boltzmann/T
            # Z close to 1.0 means ideal gas behavior
            if np.abs(Zref - 1.0) > deviation:
                Pref /= 2.0
            else:
                break
        if np.abs(Zref - 1.0) > deviation:
            raise ValueError("Failed to find pressure where the fluidum is ideal-gas like, check input parameters")
        return Pref




class PREOS(EOS):
    """
    The Peng-Robinson equation of state.
    
    Implements the Peng-Robinson cubic equation of state for calculating
    thermodynamic properties of fluids.
    """
    def __init__(self, Tc, Pc, omega, mass=0.0, phase="vapour"):
        """
           The Peng-Robinson EOS gives a relation between pressure, volume, and
           temperature with parameters based on the critical pressure, critical
           temperature and acentric factor.
           **Arguments:**
           Tc
                The critical temperature of the species
           Pc
                The critical pressure of the species
           omega
                The acentric factor of the species
           **Optional arguments:**
           mass
                The mass of one molecule of the species. Some properties can be
                computed without this, so it is an optional argument
           phase
                Either "vapour" or "liquid". If both phases coexist at certain
                conditions, properties for the selected phase will be reported.
        """
        self.Tc = Tc
        self.Pc = Pc
        self.omega = omega
        self.mass = mass
        self.phase = phase

        # Some parameters derived from the input parameters
        self.a = 0.457235 * self.Tc**2 / self.Pc
        self.b = 0.0777961 * self.Tc / self.Pc
        self.kappa = 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega**2

    @classmethod
    def from_name(cls, compound):
        """
           Initialize a Peng-Robinson EOS based on the name of the compound.
           Only works if the given compound name is included in
           'critical_acentric.csv'
        """
        # Read the data file containing parameters for a number of selected compounds
        # File is in data/ directory within the package (one level up from src/)
        module_dir = Path(__file__).parent.parent
        fn = module_dir / 'data' / 'critical_acentric.csv'
        dtype=[('compound','S20'),('mass','f8'),('Tc','f8'),('Pc','f8'),('omega','f8'),]
        data = np.genfromtxt(fn, dtype=dtype, delimiter=',')
        # Select requested compound
        if compound.encode('utf-8') not in data['compound']:
            raise ValueError(f"Could not find data for {compound} in file {fn}")
        index = np.where(compound.encode('utf-8') == data['compound'])[0]
        assert index.shape[0]==1
        mass = data['mass'][index[0]]  # amu
        Tc = data['Tc'][index[0]]  # K
        Pc = data['Pc'][index[0]] * 1e6 * Pascal  # eV/A3
        omega = data['omega'][index[0]]
        return cls(Tc, Pc, omega, mass=mass)

    def set_conditions(self, T, P):
        """
           Set the parameters that depend on T and P
           **Arguments:**
           T
                Temperature
           P
                Pressure
        """
        self.Tr = T / self.Tc  # Reduced temperature
        self.alpha = (1 + self.kappa * (1 - np.sqrt(self.Tr)))**2
        self.A = self.a * self.alpha * P / T**2
        self.B = self.b * P / T

    def polynomial(self, Z):
        """
           Evaluate the polynomial form of the Peng-Robinson equation of state
           If returns zero, the point lies on the PR EOS curve
           **Arguments:**
           Z
                Compressibility factor
        """
        return Z**3 - (1 - self.B) * Z**2 + (self.A - 2*self.B - 3*self.B**2) * Z - (
                self.A * self.B - self.B**2 - self.B**3)

    def polynomial_roots(self):
        """
            Find the real roots of the polynomial form of the Peng-Robinson
            equation of state
        """
        a = - (1 - self.B)
        b = self.A - 2*self.B - 3*self.B**2
        c = - (self.A * self.B - self.B**2 - self.B**3)
        Q = (a**2-3*b)/9
        R = (2*a**3-9*a*b+27*c)/54
        M = R**2-Q**3
        if M>0:
            S = np.cbrt(-R+np.sqrt(M))
            T = np.cbrt(-R-np.sqrt(M))
            Z = S+T-a/3

        else:
            theta = np.arccos(R/np.sqrt(Q**3))
            x1 = -2.0*np.sqrt(Q)*np.cos(theta/3)-a/3
            x2 = -2.0*np.sqrt(Q)*np.cos((theta+2*np.pi)/3)-a/3
            x3 = -2.0*np.sqrt(Q)*np.cos((theta-2*np.pi)/3)-a/3
            solutions = np.array([x1, x2, x3])
            solutions = solutions[solutions > 0.0]
            if self.phase == 'vapour':
                Z = np.amax(solutions)
            elif self.phase == 'liquid':
                Z = np.amin(solutions)
            else:
                raise NotImplementedError
        return Z

    def calculate_rho(self, T, P):
        """
           Calculate the particle density at given external conditions
           **Arguments:**
           T
                Temperature
           P
                Pressure
           **Returns:**
           rho
                The particle density
        """
        self.set_conditions(T, P)
        Z = self.polynomial_roots()
        return P / Z / boltzmann / T

    def calculate_mu_ex(self, T, P):
        """
           Evaluate the excess chemical potential at given external conditions
           **Arguments:**
           T
                Temperature
           P
                Pressure
           **Returns:**
           mu
                The excess chemical potential
           Pref
                The pressure at which the reference chemical potential was calculated
        """
        # Find a reference pressure at the given temperature for which the fluidum
        # is nearly ideal
        Pref = self.get_Pref(T, P)
        # Find compressibility factor using rho
        rho = self.calculate_rho(T, P)
        Z = P/rho/boltzmann/T
        # Add contributions to chemical potential at requested pressure
        mu = Z - 1 - np.log(Z - self.B) - self.A / np.sqrt(8) / self.B * np.log(
                    (Z + (1 + np.sqrt(2)) * self.B) / (Z + (1 - np.sqrt(2)) * self.B))
        mu += np.log(P / Pref)
        mu *= T * boltzmann
        return mu, Pref


def read_binary_log(log_path: str) -> List[Dict[str, Any]]:
    """
    Read binary log file from GCMC simulation and return list of records with trajectory data.
    
    Parameters
    ----------
    log_path : str
        Path to the binary log file (e.g., 'results/log_0.10000bar.bin')
        
    Returns
    -------
    List[Dict[str, Any]]
        List of dictionaries, each containing:
        - 'step': int - step number
        - 'uptake': int - number of adsorbed molecules
        - 'interaction_energy': float - interaction energy in eV
        - 'total_energy': float - total energy in eV
        - 'atoms': Atoms - atomic structure (framework + adsorbates)
        
    Examples
    --------
    >>> from mlip_mc import read_binary_log
    >>> data = read_binary_log('results/log_0.10000bar.bin')
    >>> print(f"Total steps: {len(data)}")
    >>> print(f"Average uptake: {np.mean([r['uptake'] for r in data]):.2f}")
    >>> # Access trajectory
    >>> first_structure = data[0]['atoms']
    """
    from ase import Atoms
    
    data = []
    
    try:
        with open(log_path, "rb") as f:
            while True:
                # Read header: step, uptake, interaction_energy, total_energy, n_atoms
                header_bytes = f.read(struct.calcsize("iiddi"))
                if len(header_bytes) < struct.calcsize("iiddi"):
                    break
                
                step, uptake, interaction_energy, total_energy, n_atoms = struct.unpack("iiddi", header_bytes)
                
                data.append({
                    'step': step,
                    'uptake': uptake,
                    'interaction_energy': interaction_energy,
                    'total_energy': total_energy,
                    'n_atoms': n_atoms
                })
    except FileNotFoundError:
        raise FileNotFoundError(f"Log file not found: {log_path}")
    except Exception as e:
        raise ValueError(f"Error reading binary log {log_path}: {e}")
    
    return data


# Widom log format 2. The framework is rigid, so storing its coordinates on
# every insertion repeated identical data (~99% of each record). Format 2 keeps
# only the inserted molecule and writes the framework once to a sidecar file.
WIDOM_LOG_MAGIC = b"MLIPMCW2"
WIDOM_LOG_HEADER = struct.Struct("=8sii")


def widom_sidecar_path(log_path) -> Path:
    """Path of the framework sidecar belonging to a format-2 Widom log."""
    log_path = Path(log_path)
    return log_path.with_name(log_path.stem + "_framework.extxyz")


def widom_record_dtype(n_ads: int) -> np.dtype:
    """Structured dtype of one format-2 Widom record for ``n_ads`` guest atoms."""
    return np.dtype({
        "names": ["trial", "adsorption_energy", "total_energy", "positions"],
        "formats": ["=i4", "=f8", "=f8", ("=f8", (n_ads, 3))],
        "offsets": [0, 8, 16, 24],
        "itemsize": 24 + 24 * n_ads,
    })


def _read_widom_log_v2(log_path: Path) -> List[Dict[str, Any]]:
    """Read a format-2 Widom log, rebuilding structures from the sidecar."""
    from ase import Atoms
    from ase.io import read as ase_read

    with open(log_path, "rb") as handle:
        magic, version, n_ads = WIDOM_LOG_HEADER.unpack(handle.read(WIDOM_LOG_HEADER.size))
        if magic != WIDOM_LOG_MAGIC or version != 2:
            raise ValueError(f"Unrecognised Widom log header in {log_path}")
        payload = handle.read()

    dtype = widom_record_dtype(n_ads)
    if len(payload) % dtype.itemsize:
        # Tolerate a torn final record from an interrupted job.
        payload = payload[: len(payload) - (len(payload) % dtype.itemsize)]
    records = np.frombuffer(payload, dtype=dtype)

    sidecar = widom_sidecar_path(log_path)
    if not sidecar.exists():
        raise FileNotFoundError(
            f"Format-2 Widom log needs its framework sidecar: {sidecar}"
        )
    framework = ase_read(sidecar)
    frame_numbers = framework.get_atomic_numbers()
    frame_positions = framework.get_positions()
    cell = framework.get_cell()
    # extxyz round-trips a multi-value info field as an array but a single value
    # as a scalar, so a monatomic adsorbate arrives 0-dimensional.
    guest_numbers = np.atleast_1d(
        np.asarray(framework.info.get("guest_numbers", [0] * n_ads), dtype=int)
    )
    if guest_numbers.size != n_ads:
        raise ValueError(
            f"Sidecar declares {guest_numbers.size} guest atom(s) but the log "
            f"header says {n_ads}: {sidecar}"
        )

    data = []
    for record in records:
        numbers = np.concatenate([frame_numbers, guest_numbers])
        positions = np.concatenate([frame_positions, record["positions"]])
        data.append({
            "trial": int(record["trial"]),
            "adsorption_energy": float(record["adsorption_energy"]),
            "total_energy": float(record["total_energy"]),
            "atoms": Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True),
        })
    return data


def read_widom_binary_log(log_path: str) -> List[Dict[str, Any]]:
    """
    Read binary log file from Widom insertion simulation and return list of records with trajectory data.
    
    Parameters
    ----------
    log_path : str
        Path to the binary log file (e.g., 'results/log_widom.bin')
        
    Returns
    -------
    List[Dict[str, Any]]
        List of dictionaries, each containing:
        - 'trial': int - trial number
        - 'adsorption_energy': float - adsorption (interaction) energy in eV
        - 'total_energy': float - total energy in eV
        - 'atoms': Atoms - atomic structure (framework + adsorbate)
        
    Examples
    --------
    >>> from mlip_mc.src.utilities import read_widom_binary_log
    >>> data = read_widom_binary_log('results/log_widom.bin')
    >>> print(f"Total valid insertions: {len(data)}")
    >>> print(f"First insertion energy: {data[0]['adsorption_energy']:.4f} eV")
    >>> # Access trajectory
    >>> first_structure = data[0]['atoms']
    """
    from ase import Atoms

    # Format 2 files start with a magic marker; anything else is the original
    # layout that stored the whole structure in every record.
    try:
        with open(log_path, "rb") as probe:
            if probe.read(len(WIDOM_LOG_MAGIC)) == WIDOM_LOG_MAGIC:
                return _read_widom_log_v2(Path(log_path))
    except FileNotFoundError:
        raise FileNotFoundError(f"Log file not found: {log_path}")

    data = []

    try:
        with open(log_path, "rb") as f:
            while True:
                # Read header: trial, adsorption_energy, total_energy, n_atoms
                header_bytes = f.read(struct.calcsize("iddi"))
                if len(header_bytes) < struct.calcsize("iddi"):
                    break

                trial, adsorption_energy, total_energy, n_atoms = struct.unpack("iddi", header_bytes)
                
                # Read atomic numbers
                numbers_bytes = f.read(n_atoms * 4)  # int = 4 bytes
                if len(numbers_bytes) < n_atoms * 4:
                    break
                numbers = struct.unpack(f"{n_atoms}i", numbers_bytes)
                
                # Read positions (n_atoms * 3 doubles)
                positions_bytes = f.read(n_atoms * 3 * 8)  # double = 8 bytes
                if len(positions_bytes) < n_atoms * 3 * 8:
                    break
                positions_flat = struct.unpack(f"{n_atoms * 3}d", positions_bytes)
                positions = np.array(positions_flat).reshape(n_atoms, 3)
                
                # Read cell (3x3 = 9 doubles)
                cell_bytes = f.read(9 * 8)  # 9 doubles = 72 bytes
                if len(cell_bytes) < 9 * 8:
                    break
                cell_flat = struct.unpack("9d", cell_bytes)
                cell = np.array(cell_flat).reshape(3, 3)
                
                # Create Atoms object
                atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True)
                
                data.append({
                    'trial': trial,
                    'adsorption_energy': adsorption_energy,
                    'total_energy': total_energy,
                    'atoms': atoms
                })
    except FileNotFoundError:
        raise FileNotFoundError(f"Log file not found: {log_path}")
    except Exception as e:
        raise ValueError(f"Error reading binary log {log_path}: {e}")
    
    return data


