import numpy as np
import streamlit as st

np.set_printoptions(linewidth=200)


class Isotropic:
    def __init__(self):
        self.E = None
        self.v = None
        self.S = None

    def set_parameters(self, E, v, stress=None):
        self.E = E
        self.v = v
        self.S = self._build_S()
        if stress is not None:
            return self.compute_strain(stress)
        return None

    def _build_S(self):
        E = self.E
        v = self.v
        S = np.array([[1/E,    -v/E,    -v/E,    0,           0,           0],
                     [-v/E,    1/E,     -v/E,    0,           0,           0],
                     [-v/E,    -v/E,    1/E,     0,           0,           0],
                     [0,       0,       0,       2*(1+v)/E,   0,           0],
                     [0,       0,       0,       0,           2*(1+v)/E,   0],
                     [0,       0,       0,       0,           0,           2*(1+v)/E]])
        return S

    def compute_strain(self, stress):
        stress = np.array(stress)
        strain = self.S @ stress
        return strain


class Orthotropic:
    def __init__(self):
        self.Ex = None
        self.Ey = None
        self.Ez = None
        self.vxy = None
        self.vxz = None
        self.vyz = None
        self.vyx = None
        self.vzx = None
        self.vzy = None
        self.Gxy = None
        self.Gxz = None
        self.Gyz = None
        self.S = None

    def set_parameters(self, Ex, Ey, Ez, vxy, vxz, vyz, Gxy, Gxz, Gyz, stress=None):
        self.Ex = Ex
        self.Ey = Ey
        self.Ez = Ez
        self.vxy = vxy
        self.vxz = vxz
        self.vyz = vyz
        self.Gxy = Gxy
        self.Gxz = Gxz
        self.Gyz = Gyz
        self.vyx = self.vxy * self.Ey / self.Ex
        self.vzx = self.vxz * self.Ez / self.Ex
        self.vzy = self.vyz * self.Ez / self.Ey
        self.S = self._build_S()
        if stress is not None:
            return self.compute_strain(stress)
        return None

    def _build_S(self):
        Ex = self.Ex
        Ey = self.Ey
        Ez = self.Ez
        Gxy = self.Gxy
        Gxz = self.Gxz
        Gyz = self.Gyz
        vyx = self.vyx
        vzx = self.vzx
        vzy = self.vzy
        S = np.array([[1/Ex,     -vyx/Ey,  -vzx/Ez, 0,          0,          0],
                      [-vyx/Ey,  1/Ey,     -vzy/Ez, 0,          0,          0],
                      [-vzx/Ez,  -vzy/Ez,  1/Ez,    0,          0,          0],
                      [0,        0,        0,       1/(2*Gyz),  0,          0],
                      [0,        0,        0,       0,          1/(2*Gxz),  0],
                      [0,        0,        0,       0,          0,          1/(2*Gxy)]])
        return S

    def compute_strain(self, stress):
        stress = np.array(stress)
        strain = self.S @ stress
        return strain


class Anisotropic:
    def __init__(self):
        self.C11 = None
        self.C12 = None
        self.C13 = None
        self.C14 = None
        self.C15 = None
        self.C16 = None
        self.C22 = None
        self.C23 = None
        self.C24 = None
        self.C25 = None
        self.C26 = None
        self.C33 = None
        self.C34 = None
        self.C35 = None
        self.C36 = None
        self.C44 = None
        self.C45 = None
        self.C46 = None
        self.C55 = None
        self.C56 = None
        self.C66 = None
        self.C = None
        self.S = None

    def set_parameters(self,
                       C11, C12, C13, C14, C15, C16,
                       C22, C23, C24, C25, C26,
                       C33, C34, C35, C36,
                       C44, C45, C46,
                       C55, C56,
                       C66,
                       stress=None):

        self.C11 = C11
        self.C12 = C12
        self.C13 = C13
        self.C14 = C14
        self.C15 = C15
        self.C16 = C16
        self.C22 = C22
        self.C23 = C23
        self.C24 = C24
        self.C25 = C25
        self.C26 = C26
        self.C33 = C33
        self.C34 = C34
        self.C35 = C35
        self.C36 = C36
        self.C44 = C44
        self.C45 = C45
        self.C46 = C46
        self.C55 = C55
        self.C56 = C56
        self.C66 = C66

        self.C = np.array([[C11, C12, C13, C14, C15, C16],
                           [C12, C22, C23, C24, C25, C26],
                           [C13, C23, C33, C34, C35, C36],
                           [C14, C24, C34, C44, C45, C46],
                           [C15, C25, C35, C45, C55, C56],
                           [C16, C26, C36, C46, C56, C66]])
        try:
            self.S = np.linalg.inv(self.C)
        except np.linalg.LinAlgError:
            raise ValueError("Stiffness matrix is not invertible!")
        if stress is not None:
            return self.compute_strain(stress)
        return None

    def compute_strain(self, stress):
        stress = np.array(stress)
        strain = self.S @ stress
        return strain


# Streamlit UI

st.title("💻 Virtual Mechanics Lab  ")
st.title("   Strain Calculator")
st.write("Calculate strain tensors from stress tensors using different elastic constitutive models")

# 1. Select elastic model
st.write("---")
model_type = st.selectbox(
    "**1. Select Elastic Constitutive Model**",
    ["Isotropic", "Orthotropic", "Anisotropic"]
)

st.write("---")

# 2. Input material properties based on model type
st.subheader("2. Input Material Properties")

if model_type == "Isotropic":
    st.write("**Material: Structural Steel**")
    col1, col2 = st.columns(2)
    with col1:
        E = st.number_input("Young's Modulus E (MPa)",
                            value=200000.0, format="%.1f")
    with col2:
        v = st.number_input("Poisson's Ratio ν", value=0.3,
                            format="%.3f", min_value=0.0, max_value=0.5)

elif model_type == "Orthotropic":
    st.write("**Material: Unidirectional Carbon Fiber Composite**")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("**x-direction (fiber)**")
        Ex = st.number_input("Ex (MPa)", value=140000.0, format="%.1f")
        vxy = st.number_input("νxy", value=0.3, format="%.3f")
        Gxy = st.number_input("Gxy (MPa)", value=5000.0, format="%.1f")
    with col2:
        st.write("**y-direction**")
        Ey = st.number_input("Ey (MPa)", value=10000.0, format="%.1f")
        vxz = st.number_input("νxz", value=0.3, format="%.3f")
        Gxz = st.number_input("Gxz (MPa)", value=5000.0, format="%.1f")
    with col3:
        st.write("**z-direction**")
        Ez = st.number_input("Ez (MPa)", value=10000.0, format="%.1f")
        vyz = st.number_input("νyz", value=0.4, format="%.3f")
        Gyz = st.number_input("Gyz (MPa)", value=3500.0, format="%.1f")

else:  # Anisotropic
    st.write("**Material: Triclinic Crystal (21 independent constants)**")
    st.info("Enter stiffness matrix components in MPa")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("**Row 1**")
        C11 = st.number_input("C₁₁", value=69900.0, format="%.1f")
        C12 = st.number_input("C₁₂", value=34000.0, format="%.1f")
        C13 = st.number_input("C₁₃", value=30800.0, format="%.1f")
        C14 = st.number_input("C₁₄", value=0.0, format="%.1f")
        C15 = st.number_input("C₁₅", value=-2400.0, format="%.1f")
        C16 = st.number_input("C₁₆", value=0.0, format="%.1f")
        st.write("**Row 2**")
        C22 = st.number_input("C₂₂", value=183500.0, format="%.1f")
    with col2:
        st.write("**Row 2 (cont.)**")
        C23 = st.number_input("C₂₃", value=5500.0, format="%.1f")
        C24 = st.number_input("C₂₄", value=0.0, format="%.1f")
        C25 = st.number_input("C₂₅", value=-7700.0, format="%.1f")
        C26 = st.number_input("C₂₆", value=0.0, format="%.1f")
        st.write("**Row 3**")
        C33 = st.number_input("C₃₃", value=179500.0, format="%.1f")
        C34 = st.number_input("C₃₄", value=0.0, format="%.1f")
    with col3:
        st.write("**Row 3 (cont.)**")
        C35 = st.number_input("C₃₅", value=7100.0, format="%.1f")
        C36 = st.number_input("C₃₆", value=0.0, format="%.1f")
        st.write("**Rows 4-6**")
        C44 = st.number_input("C₄₄", value=24900.0, format="%.1f")
        C45 = st.number_input("C₄₅", value=-7200.0, format="%.1f")
        C46 = st.number_input("C₄₆", value=0.0, format="%.1f")
        C55 = st.number_input("C₅₅", value=26800.0, format="%.1f")
        C56 = st.number_input("C₅₆", value=0.0, format="%.1f")
        C66 = st.number_input("C₆₆", value=33500.0, format="%.1f")

st.write("---")

# 3. Input stress tensor
st.subheader("3. Input Applied Stress Tensor")
st.write("Enter stress components in MPa")

col1, col2 = st.columns(2)
with col1:
    s_xx = st.number_input("σ₁₁ (σxx)", value=9.0, format="%.2f")
    s_yy = st.number_input("σ₂₂ (σyy)", value=8.0, format="%.2f")
    s_zz = st.number_input("σ₃₃ (σzz)", value=6.0, format="%.2f")
with col2:
    s_yz = st.number_input("σ₂₃ (σyz)", value=4.0, format="%.2f")
    s_xz = st.number_input("σ₁₃ (σxz)", value=5.0, format="%.2f")
    s_xy = st.number_input("σ₁₂ (σxy)", value=3.0, format="%.2f")

stress = [s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]

st.write("---")

# 4. Calculate and display results
st.subheader("4. Calculate Strain Tensor")

if st.button("🔍 Calculate Strain", type="primary", use_container_width=True):
    try:
        if model_type == "Isotropic":
            material = Isotropic()
            strain = material.set_parameters(E=E, v=v, stress=stress)

        elif model_type == "Orthotropic":
            material = Orthotropic()
            strain = material.set_parameters(
                Ex=Ex, Ey=Ey, Ez=Ez,
                vxy=vxy, vxz=vxz, vyz=vyz,
                Gxy=Gxy, Gxz=Gxz, Gyz=Gyz,
                stress=stress
            )
        else:  # Anisotropic
            material = Anisotropic()
            strain = material.set_parameters(
                C11=C11, C12=C12, C13=C13, C14=C14, C15=C15, C16=C16,
                C22=C22, C23=C23, C24=C24, C25=C25, C26=C26,
                C33=C33, C34=C34, C35=C35, C36=C36,
                C44=C44, C45=C45, C46=C46,
                C55=C55, C56=C56,
                C66=C66,
                stress=stress
            )

        st.success("Calculation completed successfully")

        # Display results
        st.write("**Resulting Strain Tensor (Voigt notation):**")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("ε₁₁ (εxx)", f"{strain[0]:.6e}")
            st.metric("ε₂₂ (εyy)", f"{strain[1]:.6e}")
            st.metric("ε₃₃ (εzz)", f"{strain[2]:.6e}")
        with col2:
            st.metric("ε₂₃ (εyz)", f"{strain[3]:.6e}")
            st.metric("ε₁₃ (εxz)", f"{strain[4]:.6e}")
            st.metric("ε₁₂ (εxy)", f"{strain[5]:.6e}")

        # Display full array
        st.write("**Complete strain vector:**")
        st.code(f"ε = {strain}", language="python")

    except Exception as e:
        st.error(f"! Error during calculation: {str(e)}")
        st.write("Please check your input parameters and try again.")

# Footer
st.write("---")
st.caption("Virtual Mechanics Lab | Elastic Constitutive Models | YL")
st.caption("© 2025 YL | University of Alberta")
