import open3d as o3d
import rerun as rr
import numpy as np
# import cv2
# import PIL
import rerun as rr
from dust3r.utils import Output


is_visualizer_init = False

class RRVisualizer :

    def __init__(self):
        rr.init("Dust3r Visualizer", spawn=True, recording_id="dust3r_vs_realdepth")
        self.intrinsics_info = o3d.camera.PinholeCameraIntrinsic(
                o3d.camera.PinholeCameraIntrinsic(640, 480,
                    383.8907470703125, 383.4200744628906,
                    317.5147705078125, 243.79476928710938
                ))
        self.intrinsics_calc = o3d.camera.PinholeCameraIntrinsic(
                o3d.camera.PinholeCameraIntrinsic(512, 384,
                    465.38876, 465.38876,
                    256, 192
                ))
        #------------- vecchia realsense --------------
        # self.intrinsics = o3d.camera.PinholeCameraIntrinsic(
        #         o3d.camera.PinholeCameraIntrinsic(
        #             1280, 720, 907.592041015625, 
        #             906.7337036132812, 647.9879760742188, 371.9378967285156
        #         ))

    def visualize_3dcloud_from_special_image_path(self,
                        name : str,
                        depthPath : str,
                        framePath : str,
                        visualize_depth : bool = False):

        depth_raw = o3d.io.read_image(depthPath)
        color_raw = o3d.io.read_image(framePath)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_raw, depth_raw, depth_scale=1000.0, 
            convert_rgb_to_intensity = False
            )

        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, 
            self.intrinsics_info)


        rr.log(name, rr.Points3D(np.asarray(pcd.points), colors = np.asarray(pcd.colors)))

    def cloud_form_depth(self, depth : np.ndarray, color : np.ndarray, w, h, fx, fy, cx, cy) -> tuple[np.ndarray, np.ndarray] :
        """
        :return: ndarray of points and their respective color
        """
        depth_raw = o3d.geometry.Image(depth.astype(np.uint16))
        color_raw = o3d.geometry.Image(color)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_raw, depth_raw, depth_scale=1000.0, 
            convert_rgb_to_intensity = False
            )

        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, 
            o3d.camera.PinholeCameraIntrinsic(
                o3d.camera.PinholeCameraIntrinsic(
                    w, h,
                    fx, fy,
                    cx, cy
                )))
        return np.asarray(pcd.points), np.asarray(pcd.colors)
    
    def visualize_3dcloud_from_points_and_color(self, name : str, points3d : np.ndarray, colorsArr : np.ndarray) :

        rr.log(name, rr.Points3D(points3d.astype(np.float64), colors = colorsArr))


    def visualize_3dcloud_from_special_image_arr(self, name : str, depth : np.ndarray, color : np.ndarray) :

        depth_raw = o3d.geometry.Image(depth.astype(np.uint16))
        color_raw = o3d.geometry.Image(color)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_raw, depth_raw, depth_scale=1000.0, 
            convert_rgb_to_intensity = False
            )

        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, 
            self.intrinsics_info)
        
        rr.log(name, rr.Points3D(np.asarray(pcd.points), colors = np.asarray(pcd.colors)))

        # rr.log(f"{name1}/pts3d", rr.Points3D(output1.pts3d, colors=output1.colors))
        # rr.log(f"{name2}/pts3d", rr.Points3D(output2.pts3d, colors=output2.colors))

        # rr.log(f"{name1}/cam/rgb", rr.Image(output1.input))
        # rr.log(f"{name1}/cam", rr.Pinhole(image_from_camera=output1.intrinsic, width=output1.width, height=output1.height))
        # rr.log(f"{name1}/cam", rr.Transform3D(mat3x3=output1.pose[:3, :3], translation=output1.pose[:3, 3]))

        # rr.log(f"{name2}/cam/rgb", rr.Image(output2.input))
        # rr.log(f"{name2}/cam", rr.Pinhole(image_from_camera=output2.intrinsic, width=output2.width, height=output2.height))
        # rr.log(f"{name2}/cam", rr.Transform3D(mat3x3=output2.pose[:3, :3], translation=output2.pose[:3, 3]))

        # if visualize_depth:
        #     rr.log(f"{name1}/cam/depth", rr.DepthImage(output1.depth_map))
        #     rr.log(f"{name2}/cam/depth", rr.DepthImage(output2.depth_map))


if __name__ == '__main__' :

        # vis = RRVisualizer() 
        # vis.visualize_3dcloud_from_path("./assets/depth_0001.png","./assets/0001.jpg")

    #------ modi per importare la dm e verificare il formato --------
    #image = PIL.Image.open("./assets/depth_0001.png")
    #print(image.mode)
    #depth_raw = cv2.imread("./assets/depth_0001.png", cv2.IMREAD_UNCHANGED)  # mantiene 16-bit
    #depth_raw = o3d.geometry.Image(depth_raw)
    #depth_np = np.asarray(depth_raw)
    #print("Depth dtype:", depth_np.dtype)
    #print("Depth min/max:", depth_np.min(), depth_np.max())
    #-----------------------------------------------------------------


    depth_raw = o3d.io.read_image("./assets/depth_0001b.png")
    color_raw = o3d.io.read_image("./assets/0001b.jpg")
    print(type(depth_raw))
    print(type(color_raw))
    
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_raw, depth_raw, depth_scale=1000.0, 
        convert_rgb_to_intensity = False
        )

    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, 
        o3d.camera.PinholeCameraIntrinsic(
                o3d.camera.PinholeCameraIntrinsic(640, 480,
                    383.8907470703125, 383.4200744628906,
                    317.5147705078125, 243.79476928710938
                )))
    plane_model, inliers = pcd.segment_plane(distance_threshold=0.01,
                                            ransac_n=3,
                                            num_iterations=1000,
                                            probability=0.9999)
    print( plane_model )
    #print(f"Plane equation: {a:.2f}x + {b:.2f}y + {c:.2f}z + {d:.2f} = 0")

    inlier_cloud = pcd.select_by_index(inliers)
    inlier_cloud = inlier_cloud.paint_uniform_color([1.0, 0, 0])
    outlier_cloud = pcd.select_by_index(inliers, invert=True)
    o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud],
                                    zoom=0.8,
                                    front=[-0.4999, -0.1659, -0.8499],
                                    lookat=[2.1813, 2.0619, 2.0999],
                                    up=[0.1204, -0.9852, 0.1215])
    #--------- visualizzazione con open3d -----------
    # vis = o3d.visualization.Visualizer()
    # vis.create_window(visible=True)
    # vis.get_render_option().background_color = [0, 1, 1]
    # vis.add_geometry(pcd)
    # vis.run()

    #pcd.transform([[1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]])
    #o3d.visualization.draw_geometries([pcd]) 
    #-------------------------------------------------