import numpy as np
import matplotlib.pyplot as plt
import logging
import xarray as xa
import pyproj # type: ignore
import sys
import cmocean.cm as cm
from netCDF4 import Dataset
import json
#from importlib import resources
from importlib_resources import files, as_file
from scipy.interpolate import RegularGridInterpolator

from .util_solvers import RayEquations, RungeKutta4
from .util_methods import make_xarray_dataArray, to_xarray_ds, check_velocity_field, check_bathymetry


logger = logging.getLogger(__name__)
logging.basicConfig(filename='ocean_wave_tracing.log', level=logging.INFO)
logging.info('\nStarted')


class Wave_tracing():
    """ Class computing the path of ocean wave rays according to the geometrical
    optics approximation.
    """
    def __init__(self, U, V,  nx, ny, nt, T, dx, dy,
                 nb_wave_rays, domain_X0, domain_XN, domain_Y0, domain_YN,
                 temporal_evolution=False,
                 d=None,DEBUG=False,**kwargs):
        """
        Args:
            U (float): eastward velocity 2D field
            V (float): northward velocity 2D field
            nx (int): number of points in x-direction of velocity domain
            ny (int): number of points in y-direction of velocity domain
            nt (int): number of time steps for computation
            T (int): Seconds. Duration of wave tracing
            dx (int): Spatial resolution in x-direction. Units conforming to U
            dy (int): Spatial resolution in y-direction. Units conforming to V
            nb_wave_rays (int): Number of wave rays to track.
            domain_*0 (float): start value of domain area in X and Y direction
            domain_*N (float): end value of domain area in X and Y direction
            temporal_evolution (bool): flag if velocity field should change in time
            d (float): 2D bathymetry field
            **kwargs
        """
        self.g = 9.81
        self.nx = nx
        self.ny = ny
        self.nt = nt
        self.dx = dx
        self.dy = dy
        self.nb_wave_rays = nb_wave_rays
        self.C = -1
        assert nb_wave_rays > 0, "Number of wave rays must be larger than zero"

        self.domain_X0 = domain_X0 # left side
        self.domain_XN = domain_XN # right side
        self.domain_Y0 = domain_Y0 # bottom
        self.domain_YN = domain_YN # top
        self.T = T

        self.temporal_evolution = temporal_evolution
        self.debug = DEBUG

        # Setting up X and Y domain
        self.x = np.linspace(domain_X0, domain_XN, nx)
        self.y = np.linspace(domain_Y0, domain_YN, ny)

        # Check the bathymetry
        if d is not None:
            self.d = check_bathymetry(d=d,x=self.x,y=self.y)
        else:
            d_static = 1e5
            logging.info(f'Hardcoding bathymetry to {d_static}m since not given.')
            self.d = check_bathymetry(d=np.ones((ny,nx))*d_static,x=self.x,y=self.y)



        # Setting up the wave rays
        self.ray_x = np.zeros((nb_wave_rays,nt))
        self.ray_y = np.zeros((nb_wave_rays,nt))
        self.ray_kx = np.zeros((nb_wave_rays,nt))
        self.ray_ky = np.zeros((nb_wave_rays,nt))
        self.ray_k = np.zeros((nb_wave_rays,nt))
        self.ray_theta = np.ma.zeros((nb_wave_rays,nt))
        self.ray_cg = np.ma.zeros((nb_wave_rays,nt)) # intrinsic group velocity
        self.ray_U = np.ma.zeros((nb_wave_rays,nt)) # U component closest to ray
        self.ray_V = np.ma.zeros((nb_wave_rays,nt)) # V component closest to ray
        self.ray_dudx = np.ma.zeros((nb_wave_rays,nt)) # derivatives of the ambient current components
        self.ray_dvdy = np.ma.zeros((nb_wave_rays,nt)) 
        self.ray_dudy = np.ma.zeros((nb_wave_rays,nt)) 
        self.ray_dvdx = np.ma.zeros((nb_wave_rays,nt)) 
        self.ray_depth = np.zeros((nb_wave_rays,nt))

        # wave rays for double derivatives
        self.ray_dvdx_2 = np.ma.zeros((nb_wave_rays,nt)) 
        self.ray_dudy_2 = np.ma.zeros((nb_wave_rays,nt)) 
        self.ray_du2_dxdy = np.ma.zeros((nb_wave_rays,nt)) 
        self.ray_dv2_dxdy = np.ma.zeros((nb_wave_rays,nt)) 

        # along-ray bathymetry gradient
        self.dsigma_dx = np.ma.zeros((nb_wave_rays,nt))
        self.dsigma_dy = np.ma.zeros((nb_wave_rays,nt))
        
        # along-ray phase velocity gradient
        self.d_cy = np.ma.zeros((nb_wave_rays,nt))
        self.d_cx = np.ma.zeros((nb_wave_rays,nt))
        
        # along-ray double derivative of phase velocities
        self.dd_cyy = np.ma.zeros((nb_wave_rays,nt))
        self.dd_cxx = np.ma.zeros((nb_wave_rays,nt))
        self.dd_cxy = np.ma.zeros((nb_wave_rays,nt))
        
        # make xarray DataArray of velocity field
        self.U = check_velocity_field(U,temporal_evolution,x=self.x,y=self.y)
        self.V = check_velocity_field(V,temporal_evolution,x=self.x,y=self.y)

        # Time
        self.dt = T/nt
        self.nb_velocity_time_steps = len(self.U.time)
        if not temporal_evolution:
            self.velocity_idt = np.zeros(nt,dtype=int)
            #logging.info('Vel idt : {}'.format(self.velocity_idt))
        else:
            t_velocity_field = U.time.data
            self.T0 = t_velocity_field[0]
            t_wr = np.arange(self.T0, self.T0+np.timedelta64(T,'s'),np.timedelta64(int(((T/nt)*1e3)),'ms'))
            self.velocity_idt = np.array([self.find_nearest(t_velocity_field,t_wr[i]) for i in range(len(t_wr))])

        self.kwargs = kwargs


    def check_CFL(self, cg, max_speed):
        """ Method for checking the Courant, Friedrichs, and Lewy
            condition for numerical intergration
        """
        dt = self.dt
        DX = np.abs(np.min([self.dx,self.dy])) 

        assert cg>=0, "Group velocity must be positive. Currently {}".format(cg)
        assert max_speed>=0,  "Maximum current speed must be positive. Currently {}".format(max_speed)

        u = cg+max_speed

        C = u*(dt/DX)

        if C<=1:
            logger.info('Courant number is {}'.format(np.round(C,2)))
        else:
            logger.warning('Courant number is {}'.format(np.round(C,2)))

        self.C = C


    def find_nearest(self,array, value):
        """ Method finding nearest indices to a position in array

        Args:
            array: Array containg to be compared with the value
            value (float): value to which index in array should be found

        Returns:
            idx (int): Index of the array which is closest to the value
        """

        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return idx

    def field_interp(self, xp, yp, idt0, idt1, w):
        """ Method for interpolating the gridded field values closest to point (xp,yp). Inspired
        by interacting with Claude LLM.

        The interpolation is bilinear in space using scipy, while in time weightening the closest in time

        args:
            xp (float): x-point in space
            yp (float): y-point in space
            idt0 (int): first time index
            idt1 (int): last time index
            w (float): time weight

        returns:
            directory of values for each field value, with key corresponding to the name
        """
        # Fix edge values, such that rays leaving domain use boundary values
        points = np.column_stack([np.clip(a=yp, a_min=self.y.min(),a_max=self.y.max()), # y
                                  np.clip(a=xp, a_min=self.x.min(),a_max=self.x.max()) # x
                                ])

        values = self._interp[idt0](points) # interpolate the points for all fields

        # if between time-steps, weight field closest in time
        if idt0 != idt1 and w>0:
            values = (1-w)*values + w*self._interp[idt1](points) 

        return dict(zip(self._field_names, values.T)) # Dictionary with values as key-value pairs



    def c_intrinsic(self,k,d,group_velocity=False):
        """ Computing the intrinsic wave phase and group velocity according
        to the general dispersion relation

        Args:
            k (float): wave number (numpy array)
            d (float): depth (numpy array)
            group_velocity (bool): returns group velocity (True) or phase
                velocity (False)

        Returns:
            instrinsic velocity (float): group or phase velocity depending on
                flag
        """

        g=self.g
        dw_criteria = k*d>25

        if dw_criteria.all():
            c_in = np.sqrt(g/k)
            n=0.5
        else:
            c_in = np.sqrt((g/k)*np.tanh(k*d)) #intrinsic
            n = 0.5 * (1 + (2*k*d)/np.sinh(2*k*d))

        if group_velocity:
            return c_in*n
        else:
            return c_in

    def sigma(self,k,d):
        """ Intrinsic frequency dispersion relation

        Args:
            k (float): Wave number
            d (float): depth

        Returns:
            sigma (float): intrinsic frequency
        """

        g=self.g
        sigma = np.sqrt(g*k*np.tanh(k*d))
        return sigma

    def dsigma_dxy(self,k,ray_depths,ray_depth_gradient):
        """ Compute the gradient of sigma in either the x- or y-direction depending
        on if the input ray_depth_gradient is in x- or y-.
        """

        kd = k*ray_depths
        dsigma = 0.5*k*np.sqrt((self.g*k) / np.tanh(kd)) * (1-(np.tanh(kd))**2) * ray_depth_gradient
        return dsigma
    
    def dc_dxy(self,k,ray_depths,ray_depth_gradient):
        """ Compute the phase speed gradient in either x- or y-direction depnding on the 
        on the input ray_depth_gradient
        """
        kd = k*ray_depths
        nabla_c = 0.5*np.sqrt((self.g*k) / np.tanh(kd)) * (1-(np.tanh(kd))**2) *ray_depth_gradient
        return nabla_c
        
 
    def dc_dxy_2(self,k,ray_depths,ray_depth_gradient_1,ray_depth_gradient_2,ray_depth_double_gradient):
        """ Compute the double derivative of the phase speed in either xx-, xy-, yx-, or yy-direction depending on the input
        ray_depth_gradient, and ray_depth_double_gradient
        """
        
        kd = k*ray_depths
        T = np.tanh(kd)
        alpha =  0.5*np.sqrt(self.g*k)

        C = ( (-2*T*k*(1-T**2)*np.sqrt(T)) - (k/np.sqrt(T))*(1-T**2)*(1-T**2) ) / T
        D = (1-T**2)/np.sqrt(T)

        cross_gradient = ray_depth_gradient_1*ray_depth_gradient_2

        double_derivative_c = alpha*C*(cross_gradient) + alpha * D * ray_depth_double_gradient
        
        return double_derivative_c
 

    def c_xy(self,k,idxs,idys,ray_depths):
        """ Compute the double cross derivative of the phase speed in xy-direction 
        """
        
        kd = k*ray_depths
        T = np.tanh(kd)
        alpha =  0.5*np.sqrt(self.g*k)

        C = ( (-2*T*k*(1-T**2)*np.sqrt(T)) - (k/np.sqrt(T))*(1-T**2)*(1-T**2) ) / T
        D = (1-T**2)/np.sqrt(T)

        nabla_d_rays_x = self.dddx.values[idys,idxs]
        nabla_d_rays_y = self.dddy.values[idys,idxs]
        nabla_d_2_rays = self.ddd2xy.values[idys,idxs]

        cxy = alpha*C*(nabla_d_rays_x*nabla_d_rays_y) + alpha * D * nabla_d_2_rays
        
        return cxy

    def wave(self,T,theta,d,U=0,V=0):
        """ Method computing wave number from initial wave period.
        Solving implicitly for the wave number k, with initial guess from the approximate
        wave number according to Eckart (1952)

        Args:
            T (float): Wave period
            theta (float): radians. Wave direction
            d (float): water depth [m]
            U (float): ambient current in x-direction [m/s]
            V (float): ambient current in y-direction [m/s]


        Returns:
            k0 (float): wave number
            ray_kx0 (float): wave number in x-direction
            ray_ky0 (float): wave number in y-direction
        """

        g=self.g

        sigma = (2*np.pi)/T
        k0 = (sigma**2)/g

        # approximation of wave number according to Eckart (1952)
        alpha = k0*d
        k_approx = (alpha/np.sqrt(np.tanh(alpha)))/d

        from scipy.optimize import fsolve

        def k_imp(kk, d=d, g=g,T=T,U=U,V=V):
            kx_ap = kk*np.cos(theta)
            ky_ap = kk*np.sin(theta)
            return (np.sqrt((g*kk * np.tanh(kk*d)))+ kx_ap*U + ky_ap*V ) - (2*np.pi)/T 
        
        
        k = fsolve(k_imp,k_approx)
        k = k.squeeze()

        kx = k*np.cos(theta)
        ky = k*np.sin(theta)
        #logger.info('wave: {}, {},{}, and diff {}'.format(k,kx,ky,np.abs(k_approx)))
        return k,kx,ky


    def set_initial_condition(self, wave_period, theta0,**kwargs):
        """ Setting inital conditions for the domain. Support domain side and
            initial x- and y-positions. However, side trumps initial position
            if both are given.

            args:
            wave_period (float): Wave period.
            theta0 (rad, float): Wave initial direction. In radians.
                         (0,.5*pi,pi,1.5*pi) correspond to going
                         (right, up, left, down).

            **kwargs
                incoming_wave_side (str): side for incoming wave direction
                                            [left, right, top, bottom]
                ipx (float, array of floats): initial position x
                ipy (float, array of floats): initial position y
        """

        nb_wave_rays = self.nb_wave_rays

        valid_sides = ['left', 'right','top','bottom']

        if 'incoming_wave_side' in kwargs:
            i_w_side = kwargs['incoming_wave_side']

            if not i_w_side in valid_sides:
                logger.info('Invalid initial side. Left will be used.')
                i_w_side = 'left'

            if i_w_side == 'left':
                xs = np.ones(nb_wave_rays)*self.domain_X0
                ys = np.linspace(self.domain_Y0, self.domain_YN, nb_wave_rays)

            elif i_w_side == 'right':
                xs = np.ones(nb_wave_rays)*self.domain_XN
                ys = np.linspace(self.domain_Y0, self.domain_YN, nb_wave_rays)

            elif i_w_side == 'top':
                xs = np.linspace(self.domain_X0, self.domain_XN, nb_wave_rays)
                ys = np.ones(nb_wave_rays)*self.domain_YN

            elif i_w_side == 'bottom':
                xs = np.linspace(self.domain_X0, self.domain_XN, nb_wave_rays)
                ys = np.ones(nb_wave_rays)*self.domain_Y0

        else:
            logger.info('No initial side given. Try with discrete points')

            ipx = kwargs.get('ipx', None)
            ipy = kwargs.get('ipy', None)

            if ipx is None and ipy is None:
                logger.info('No initial position points given. Left will be used')
                xs = np.ones(nb_wave_rays)*self.domain_X0
                ys = np.linspace(self.domain_Y0, self.domain_YN, nb_wave_rays)

            else:
                # First check initial position x
                if np.isfinite(ipx).all():
                    #Check if it is an array
                    if isinstance(ipx,np.ndarray):
                        assert nb_wave_rays == len(kwargs['ipx']), "Need same dimension on initial x-values"
                        xs=ipx.copy()
                    # if not, use it as single value
                    else:
                        ipx = np.ones(nb_wave_rays)*ipx
                        xs=ipx.copy()

                if np.isfinite(ipy).all():
                    if isinstance(ipy,np.ndarray):
                        assert nb_wave_rays == len(kwargs['ipy']), "Need same dimension on initial x-values"
                        ys=ipy.copy()
                    else:
                        ipy = np.ones(nb_wave_rays)*ipy
                        ys=ipy.copy()


        # Set initial position
        self.ray_x[:,0] = xs
        self.ray_y[:,0] = ys

        #Theta0
        if type(theta0) is float or type(theta0) is int:
            theta0 = np.ones(nb_wave_rays)*theta0
        elif isinstance(theta0,np.ndarray):
            assert nb_wave_rays == len(theta0), "Initial values must have same dimension as number of wave rays"
        else:
            logger.error('Theta0 must be either float or numpy array. Terminating.')
            sys.exit()


        # set inital wave properties
        logger.error(f'{self.velocity_idt}, {len(self.velocity_idt)}')
        for i in range(nb_wave_rays):
            self.ray_k[i,0], self.ray_kx[i,0], self.ray_ky[i,0] = self.wave(T=wave_period,
                                                                theta=theta0[i],
                                                                d=self.d.sel(y=ys[i],x=xs[i],method='nearest').values,
                                                                U=self.U.isel(time=self.velocity_idt[0]).sel(y=ys[i],x=xs[i],method='nearest').values,
                                                                V=self.V.isel(time=self.velocity_idt[0]).sel(y=ys[i],x=xs[i],method='nearest').values
                                                                )
            self.ray_cg[i,0] = self.c_intrinsic(k=self.ray_k[i,0],d=self.d.sel(y=ys[i],x=xs[i],method='nearest'),group_velocity=True)

        # set inital wave propagation direction
        self.ray_theta[:,0] = theta0

        #Check the CFL condition
        self.check_CFL(cg=np.nanmax(self.ray_cg[:,0]),max_speed=np.nanmax(np.sqrt(self.U**2+self.V**2)))


    def _make_gridded_static_fields_and_interpolator(self):
        """ Method for collecting the gridded static fields - including their gradients - 
        into a 'temporal' dictionary of horizontal bilinear interpolators.
    
        """
        logger.info('Creating interpolator')

        ###
        # 1. Bathymetry gradients
        ###
 
        # Computing the horizontal gradients of the bathymetry
        self.dddx = self.d.differentiate(coord='x',edge_order=2) #dd/dx
        self.dddy = self.d.differentiate(coord='y',edge_order=2)
        
        # Computing the Hessian of the bathymetry
        self.dddx_2 = self.dddx.differentiate(coord='x',edge_order=2) #d^2 d/dx^2
        self.dddy_2 = self.dddy.differentiate(coord='y',edge_order=2)
        self.dddxy_2 = self.dddx.differentiate(coord='y',edge_order=2)
        
        ###
        # 2. Velocity gradients, which are quasi-stationary (i.e. have time dependance)
        ###
        
        # Compute the horizontal velocity gradients
        dudx = self.U.differentiate('x')
        dudy = self.U.differentiate('y')
        dvdx = self.V.differentiate('x')
        dvdy = self.V.differentiate('y')
        
        self.dudy = dudy
        self.dudx = dudx
        self.dvdy = dvdy
        self.dvdx = dvdx

        # Compute the double spatial (and cross) derivatives the velocity fields
        dvdx_2 = dvdx.differentiate('x')
        dudy_2 = dudy.differentiate('y')
        dudxdy_2 = dudx.differentiate('y')
        dvdxdy_2 = dvdx.differentiate('y')

        ###
        # 3. dictify fields 
        ###

        static_fields = {'d': self.d,
                         'dddx': self.dddx,
                         'dddy': self.dddy,
                         'dddx_2': self.dddx_2,
                         'dddy_2': self.dddy_2,
                         'dddxy_2': self.dddxy_2
                         }

        temporal_fields = {'U':self.U,
                           'V':self.V,
                           'dudx': dudx,
                           'dudy': dudy,
                           'dvdx': dvdx,
                           'dvdy': dvdy,
                           'dvdx_2': dvdx_2,
                           'dudy_2': dudy_2,
                           'dudxdy_2': dudxdy_2,
                           'dvdxdy_2': dvdxdy_2
                           }

        self._field_names = list(static_fields) + list(temporal_fields)

        ###
        # 4. Make a bilinear interpolator for each static horizontal field, including each velocity time index
        ###

        static_values = [f.values for f in static_fields.values()] # bahty fields
        temporal_values = [f.transpose('time','y','x').values for f in temporal_fields.values()] # current fields

        self._interp = {} # make interpolator as a dictionary, and accessbile as a self. variable
        

        # Adds an interpolator for all horizontal fields for each unique velocity index
        for idt in np.unique(self.velocity_idt): 
            stacked_values = np.stack(static_values + [f[idt] for f in temporal_values], axis=-1)
            logger.info('idt: {} in interpolator, and size of stacked values: {}'.format(idt, stacked_values.shape))
            self._interp[idt] = RegularGridInterpolator((self.y,self.x),
                                                        stacked_values,
                                                        method='linear',
                                                        bounds_error=False, # fills in fill value if outside domain. Check if None or NaN should be used
                                                        fill_value=None)

    def _store_intermediate_values(self,n,u,idt):
        """ Method for storing / updating along-ray values for each time step
        """
        x,y,kx,ky = u

        # 1. Find the field values for each ray closest at the time idt
        ray_values = self.field_interp(xp=x,yp=y,idt0=idt, idt1=idt,w=0)

        k = np.sqrt(kx**2 + ky**2)
        d = ray_values['d']


        # 2. Store values
        self.ray_x[:,n], self.ray_y[:,n] = x,y
        self.ray_kx[:,n], self.ray_ky[:,n] = kx,ky
        self.ray_k[:,n] = k

        self.ray_cg[:,n] = self.c_intrinsic(k,d=d,group_velocity=True)
        
        self.ray_theta[:,n] = np.arctan2(ky,kx) # local wave direction
        self.ray_theta[:,n] = np.mod(self.ray_theta[:,n],(2*np.pi)) #keep angles between 0 and 2pi
        self.ray_depth[:,n] = d

        # Current and its gradients
        self.ray_U[:,n] = ray_values['U']
        self.ray_V[:,n] = ray_values['V']

        self.ray_dudx[:,n] = ray_values['dudx']
        self.ray_dvdy[:,n] = ray_values['dvdy']
        self.ray_dudy[:,n] = ray_values['dudy']
        self.ray_dvdx[:,n] = ray_values['dvdx']
        
        self.ray_dvdx_2[:,n] = ray_values['dvdx_2']
        self.ray_dudy_2[:,n] = ray_values['dudy_2']
        self.ray_du2_dxdy[:,n] = ray_values['dudxdy_2']
        self.ray_dv2_dxdy[:,n] = ray_values['dvdxdy_2']

        # wave celcerity gradients
        self.d_cx[:,n] = self.dc_dxy(k=k, ray_depths=d, ray_depth_gradient=ray_values['dddx'])
        self.d_cy[:,n] = self.dc_dxy(k=k, ray_depths=d, ray_depth_gradient=ray_values['dddy'])

        self.dd_cxx[:,n] = self.dc_dxy_2(k=k, ray_depths=d, 
                                         ray_depth_gradient_1=ray_values['dddx'], 
                                         ray_depth_gradient_2=ray_values['dddx'], 
                                         ray_depth_double_gradient=ray_values['dddx_2'])
        self.dd_cyy[:,n] = self.dc_dxy_2(k=k, ray_depths=d, 
                                         ray_depth_gradient_1=ray_values['dddy'], 
                                         ray_depth_gradient_2=ray_values['dddy'], 
                                         ray_depth_double_gradient=ray_values['dddy_2'])
        self.dd_cxy[:,n] = self.dc_dxy_2(k=k, ray_depths=d, 
                                         ray_depth_gradient_1=ray_values['dddx'], 
                                         ray_depth_gradient_2=ray_values['dddy'], 
                                         ray_depth_double_gradient=ray_values['dddxy_2'])
        

    def solve(self, solver=RungeKutta4):
        """ Solve the geometrical optics equations numerically by means of the
            method of characteristics
        """

        if not callable(solver):
            raise TypeError('f is %s, not a solver' % type(solver))

        nt = self.nt
        velocity_idt = self.velocity_idt
        counter=0
        t = np.linspace(0,self.T,nt)
        dt = self.dt
        
        #======================================================
        ### Generate interpolators
        #======================================================

        self._make_gridded_static_fields_and_interpolator() 
        
        #======================================================
        ### numerical integration of the wave ray equations ###
        #======================================================

        u = np.array([self.ray_x[:,0], self.ray_y[:,0],self.ray_kx[:,0], self.ray_ky[:,0]]) # the state vector
        f = RayEquations(self) # rhs.

        for n in range(0,nt-1):
            ### Store along-ray values
            self._store_intermediate_values(u=u,n=n,idt=velocity_idt[n])
            
            # update the step
            f.set_step(t0=t[n],t1=t[n+1],idt0=velocity_idt[n],idt1=velocity_idt[n+1])
            
            # advance the equation
            u=solver.advance(u=u,f=f,k=n,t=t)

            counter += 1

        ###
        # Store the last along-ray values
        ###
        self._store_intermediate_values(u=u,n=n,idt=velocity_idt[n]) #n = nt-1

        ###
        # Set last values to nan
        ###
        self.ray_x[:,n+1] = np.nan
        self.ray_y[:,n+1] = np.nan
        self.ray_kx[:,n+1] = np.nan
        self.ray_ky[:,n+1] = np.nan


        logging.info('Stoppet at time idt: {}'.format(velocity_idt[n]))

    def to_ds(self,**kwargs):
        """Convert wave ray information to xarray object"""

        if 'proj4' in kwargs:
            lons,lats = self.to_latlon(kwargs['proj4'])
        else:
            lons = np.zeros((self.nb_wave_rays,self.nt))
            lats = lons.copy()

        variables = {'ray_k':self.ray_k,
                    'ray_kx':self.ray_kx,
                    'ray_ky':self.ray_ky,
                    'ray_x':self.ray_x,
                    'ray_y':self.ray_y,
                    'ray_U':self.ray_U,
                    'ray_V':self.ray_V,
                    'ray_theta':self.ray_theta,
                    'ray_cg':self.ray_cg,
                    'ray_depth':self.ray_depth,
                    'ray_lat': lats,
                    'ray_lon':lons,
                    'ray_dudx':self.ray_dudx,
                    'ray_dvdy':self.ray_dvdy,
                    'ray_dudy':self.ray_dudy,
                    'ray_dvdx':self.ray_dvdx
                    }

        source = files('ocean_wave_tracing').joinpath('ray_metadata.json')
        with as_file(source) as sfile:
            logging.info('Loading JSON file')
            data = json.loads(sfile.read_text())
            logging.info('Finished loading JSON file')

        # relative time
        t = np.linspace(0,self.T,self.nt)
        ray_id = np.arange(self.nb_wave_rays)

        vars = [make_xarray_dataArray(var=variables[vname], t=t,rays=ray_id,name=vname,attribs=data[vname]) for vname in list(variables.keys())]

        return to_xarray_ds(vars)

    def ray_density(self,x_increment, y_increment, plot=False):
        """ Method computing ray density within boxes. The density of wave rays
        can be used as proxy for wave energy density

        Args:
            x_increment (int): size of box in x direction. Length = x_increment*dx
            y_increment (int): size of box in y direction. Length = y_increment*dy

        Returns:
            xx (2d): x grid
            yy (2d): y grid
            hm (2d): heat map of wave ray density

        #>>> wt = Wave_tracing(U=1,V=1,nx=1,ny=1,nt=1,T=1,dx=1,dy=1,wave_period=1, theta0=1,nb_wave_rays=1,domain_X0=0,domain_XN=0,domain_Y0=0,domain_YN=1,incoming_wave_side='left')
        #>>> wt.solve()
        #>>> wt.ray_density(x_increment=20,y_increment=20)
        """
        xx,yy=np.meshgrid(self.x[::x_increment],self.y[::y_increment])
        hm = np.zeros(xx.shape) # heatmap
        xs = xx[0]
        ys = yy[:,0]

        counter=0
        for i in range(0,self.nb_wave_rays):
            for idx in range(len(xs)-1):
                x0, xn = xs[idx],xs[idx+1]
                for idy in range(len(ys)-1):
                    y0, yn = ys[idy],ys[idy+1]
                    counter+=1
                    valid_x = (self.ray_x[i,:]>x0)*(self.ray_x[i,:]<xn)
                    if (np.any((self.ray_y[i,:][valid_x]>y0)*(self.ray_y[i,:][valid_x]<yn))):
                        hm[idy,idx]+=1

        if plot:
            plt.pcolormesh(xx,yy,hm)
            plt.colorbar()
            for i in range(0,self.nb_wave_rays):
                plt.plot(self.ray_x[i,:],self.ray_y[i,:],'-r',alpha=0.3)
            plt.scatter(xx,yy);plt.show()

        return xx,yy,hm

    def to_latlon(self, proj4):
        """ Method for reprojecting wave rays to latitude/longitude values

        Args:
            proj4 (str): proj4 string

        Returns:
            lons (2d): wave rays in longitude
            lats (2d): wave rays in latitude
        """
        lats = np.zeros((self.nb_wave_rays,self.nt))
        lons = np.zeros((self.nb_wave_rays,self.nt))
        #print(pyproj.__dict__.keys())
        for i in range(self.nb_wave_rays):
            lons[i,:],lats[i,:] = pyproj.Transformer.from_proj(proj4,'epsg:4326', always_xy=True).transform(self.ray_x[i,:], self.ray_y[i,:])

        return lons, lats
    
    def get_ray_curvature(self,decomposed=False):
        """ Compute the approximate analytical ray curvature after Halsne and Li (2025, in rev.)
        """

        # Tangent and normal vector
        ds_ray = self.to_ds()
        eo=2
        xprime=ds_ray.ray_x.differentiate(coord='time',edge_order=eo)
        yprime=ds_ray.ray_y.differentiate(coord='time',edge_order=eo)

        arclength=np.sqrt(xprime**2+yprime**2)
        nx, ny = -yprime/arclength, xprime/arclength

        # intrinsic phase velocity
        non_normalized_ray_curvature_depth = -((nx*self.d_cx) + (ny*self.d_cy)) # NOTE: The negative sign is taken into account here
        
        vorticity = ds_ray.ray_dvdx-ds_ray.ray_dudy #ray curvature currents

        group_velocity = ds_ray.ray_cg 

        # Compute the curvature
        ray_curvature_curr = vorticity/group_velocity
        ray_curvature_depth = non_normalized_ray_curvature_depth/group_velocity 
        ray_curvature_tot = ray_curvature_curr + ray_curvature_depth 

        if decomposed:
            return ray_curvature_tot, ray_curvature_depth, ray_curvature_curr
        else:
            return ray_curvature_tot

    def get_shoaling_coefficient(self):
        """ Compute the shoaling coefficient due to group velocity changes
        """
        ds_ray = self.to_ds()
        sc=np.sqrt(ds_ray.ray_cg[:,0]/ds_ray.ray_cg)
        sc.attrs['units']='-'
        sc.attrs['long_name']='Shoaling coefficient'
        return sc